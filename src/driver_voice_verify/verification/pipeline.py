"""车厢录音核验。注册是唯一写模板的入口，录音核验只读模板并按需原子批量建复核工单。"""

from __future__ import annotations

import hashlib
import io
import math
import time
from pathlib import Path

import numpy as np
import torch

from driver_voice_verify.adapters import (
    CAMPlusPlusAdapter,
    ReviewLLMClient,
    VADAdapter,
    create_campp_adapter,
    create_review_llm_client,
    create_vad_adapter,
)
from driver_voice_verify.adapters.camplusplus import _validate_state_dict_sanity, is_fallback_mode
from driver_voice_verify.audio import (
    decode_audio_bytes,
    decode_audio_with_metadata,
    extract_log_mel,
)
from driver_voice_verify.audio.features import validate_waveform_array
from driver_voice_verify.audio.ffmpeg_decoder import DecoderBackend
from driver_voice_verify.audio.intervals import verification_windows
from driver_voice_verify.config import Settings
from driver_voice_verify.exceptions import (
    AudioValidationError,
    DriverNotEnrolledError,
    EncoderMismatchError,
    ModelLoadError,
)
from driver_voice_verify.models import TinyAudioCNN
from driver_voice_verify.models.tiny_audio_cnn import build_eval_inference_copy
from driver_voice_verify.schemas import (
    MAX_AI_NOTE_LENGTH,
    DecisionLabel,
    EnrollDriverResponse,
    RecordingVerificationResponse,
    SegmentVerificationResult,
    SpeechInterval,
)
from driver_voice_verify.verification.calibrator import load_calibrated_thresholds
from driver_voice_verify.verification.template_store import VoiceTemplateStore


class DriverVoiceVerificationPipeline:
    """按录音固定模板快照，按片段给出声纹核验结论。"""

    def __init__(
        self,
        *,
        settings: Settings,
        filter_model: TinyAudioCNN | None = None,
        vad_adapter: VADAdapter | None = None,
        campp_adapter: CAMPlusPlusAdapter | None = None,
        review_llm: ReviewLLMClient | None = None,
        store: VoiceTemplateStore | None = None,
        use_calibrated_thresholds: bool | None = None,
    ) -> None:
        self.settings = settings
        self.vad = vad_adapter or create_vad_adapter(settings)
        self.campp = campp_adapter or create_campp_adapter(settings)
        self.review_llm = review_llm or create_review_llm_client(settings)
        self.store = store or VoiceTemplateStore(
            settings.store_db_path,
            encryption_key=settings.template_encryption_key,
            deletion_audit_retention_days=getattr(settings, 'deletion_audit_retention_days', 365),
        )
        # 仅为兼容既有评测代码读取；汇总字段一律用请求局部变量，不读此共享状态。
        self.last_decoder_used: DecoderBackend = settings.audio_decoder_backend

        # 校准阈值绑定主编码器坐标系。fallback 分数不套用这套阈值（见 _verify_window）。
        if use_calibrated_thresholds is None:
            use_calibrated_thresholds = settings.threshold_mode == "calibrated"
        if use_calibrated_thresholds:
            thresholds = load_calibrated_thresholds(
                settings.calibration_thresholds_path,
                encoder_id=self._primary_encoder_id(),
            )
            if thresholds is None:
                raise ModelLoadError("尚无校准阈值，请先在校准集上生成阈值文件。")
            self.reject_threshold, self.accept_threshold = thresholds
            self.thresholds_source = "calibration_split_artifact"
        else:
            self.reject_threshold = settings.verify_reject_threshold
            self.accept_threshold = settings.verify_accept_threshold
            self.thresholds_source = "fixed"

        if filter_model is None:
            ckpt = Path(settings.filter_checkpoint_path)
            if not ckpt.is_file():
                raise ModelLoadError("TinyAudioCNN 权重缺失，请先训练或指定过滤模型。")
            # 先哈希后加载并包装错误：裸异常不冒泡，哈希对应实际加载的字节。
            raw_ckpt = ckpt.read_bytes()
            self.filter_checkpoint_sha256 = hashlib.sha256(raw_ckpt).hexdigest()
            try:
                state = torch.load(io.BytesIO(raw_ckpt), map_location="cpu", weights_only=True)
            except Exception as exc:
                raise ModelLoadError(f"TinyAudioCNN 权重加载失败，请检查 {ckpt.name}。") from exc
            _validate_state_dict_sanity(state, source_name=ckpt.name)
            filter_model = TinyAudioCNN()
            try:
                filter_model.load_state_dict(state)
            except Exception as exc:
                raise ModelLoadError(
                    f"TinyAudioCNN 权重与模型结构不匹配，请检查 {ckpt.name}。"
                ) from exc
        else:
            self.filter_checkpoint_sha256 = ""
            self._check_filter_model_sanity(filter_model)
        self.filter_model = filter_model.eval()
        self._fast_filter_model: TinyAudioCNN | None = (
            build_eval_inference_copy(self.filter_model)
            if type(self.filter_model) is TinyAudioCNN
            else None
        )
        self.filter_weights_loaded = True

    @staticmethod
    def _check_filter_model_sanity(model: TinyAudioCNN) -> None:
        """启动期权重健全性检查：NaN/全零权重健康检查能过、每请求才抛的问题在此拦截。"""
        _validate_state_dict_sanity(model.state_dict(), source_name="播报过滤模型")

    def _primary_encoder_id(self) -> str:
        return str(getattr(self.campp, "primary_encoder_id", self.campp.encoder_id))

    def _validate_waveform(
        self,
        waveform: np.ndarray,
        *,
        min_samples: int | None = None,
        sample_rate: int | None = None,
    ) -> np.ndarray:
        """校验波形契约：一维单声道、浮点 dtype、有限、幅度 [-1, 1]、采样率与配置一致。"""
        arr = validate_waveform_array(
            waveform,
            sample_rate=sample_rate,
            expected_sample_rate=self.settings.sample_rate,
        )
        if min_samples is not None and len(arr) < min_samples:
            raise AudioValidationError("音频片段时长过短。")
        return arr

    def _template(self, driver_id: str) -> tuple[np.ndarray, int, str]:
        # 模板按主编码器 ID 查找。降级期间注册的旧模板（fallback ID）在此明确
        # 报错并给出可重注册路径，不再报含糊的坐标系矛盾后永久不可用。
        encoder_id = self._primary_encoder_id()
        try:
            entry = self.store.get_template(driver_id, encoder_id=encoder_id)
        except EncoderMismatchError as exc:
            raise ModelLoadError(
                f"司机 {driver_id} 的注册模板与当前主声纹编码器不匹配"
                "（可能为远程服务降级期间以备用编码器注册）。模板不可跨坐标系沿用，"
                "请在主声纹服务恢复后重新注册该司机。"
            ) from exc
        if entry is None:
            raise DriverNotEnrolledError(f"司机 {driver_id} 尚未注册声纹模板。")
        return entry[0], entry[1], encoder_id

    def _evidence_window(
        self, wav: np.ndarray, start_sec: float, end_sec: float
    ) -> tuple[np.ndarray, float, float]:
        """统一证据窗口：长片段过滤器与声纹都看中心 segment_seconds，时间戳如实标注该范围。"""
        target_samples = int(self.settings.sample_rate * self.settings.segment_seconds)
        if len(wav) <= target_samples:
            return wav, start_sec, start_sec + len(wav) / self.settings.sample_rate
        offset = (len(wav) - target_samples) // 2
        evidence_start = start_sec + offset / self.settings.sample_rate
        evidence_end = evidence_start + target_samples / self.settings.sample_rate
        return wav[offset : offset + target_samples], evidence_start, evidence_end

    def _extract_mel(self, segment_wav: np.ndarray) -> np.ndarray:
        target_samples = int(self.settings.sample_rate * self.settings.segment_seconds)
        return extract_log_mel(
            segment_wav,
            sample_rate=self.settings.sample_rate,
            n_fft=self.settings.n_fft,
            win_length=self.settings.win_length,
            hop_length=self.settings.hop_length,
            n_mels=self.settings.n_mels,
            target_samples=target_samples,
        )

    @torch.no_grad()
    def predict_natural_speech_prob(self, log_mel: np.ndarray) -> float:
        raw = np.asarray(log_mel)
        if raw.dtype.kind not in "fiu" or raw.ndim != 2:
            raise AudioValidationError(
                f"Log-Mel 输入必须为二维实数数组，收到 dtype={raw.dtype}, shape={raw.shape}。"
            )
        arr = np.asarray(raw, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise AudioValidationError("Log-Mel 输入包含 NaN/Inf 非有限值。")
        if self._fast_filter_model is not None:
            tensor = (
                torch.from_numpy(np.ascontiguousarray(arr))
                .unsqueeze(0)
                .unsqueeze(0)
                .to(memory_format=torch.channels_last)
            )
            prob = float(self._fast_filter_model.predict_natural_speech_prob(tensor)[0].item())
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0)
            prob = float(self.filter_model.predict_natural_speech_prob(tensor)[0].item())
        if not math.isfinite(prob) or not 0.0 <= prob <= 1.0:
            raise ModelLoadError("播报过滤模型输出了无效概率值。")
        return prob

    @torch.no_grad()
    def _predict_natural_speech_probs_batch(self, log_mels: list[np.ndarray]) -> list[float]:
        """多窗口录音单次批推理播报过滤，数学上与逐窗口推理一致，避免 N 次小 batch 调度开销。"""
        if not log_mels:
            return []
        if len(log_mels) == 1 or "predict_natural_speech_prob" in self.__dict__:
            return [self.predict_natural_speech_prob(mel) for mel in log_mels]
        shapes = {mel.shape for mel in log_mels}
        if len(shapes) != 1:
            return [self.predict_natural_speech_prob(mel) for mel in log_mels]
        stacked = np.stack([np.asarray(mel, dtype=np.float32) for mel in log_mels], axis=0)
        if stacked.ndim != 3 or not np.isfinite(stacked).all():
            raise AudioValidationError("批量 Log-Mel 输入包含非法形状或 NaN/Inf 非有限值。")
        if self._fast_filter_model is not None:
            tensor = (
                torch.from_numpy(np.ascontiguousarray(stacked))
                .unsqueeze(1)
                .to(memory_format=torch.channels_last)
            )
            probs = self._fast_filter_model.predict_natural_speech_prob(tensor).tolist()
        else:
            tensor = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(1)
            probs = self.filter_model.predict_natural_speech_prob(tensor).tolist()
        out = [float(p) for p in probs]
        if any(not math.isfinite(p) or not 0.0 <= p <= 1.0 for p in out):
            raise ModelLoadError("播报过滤模型输出了无效概率值。")
        return out

    def classify_cosine_score(self, cosine_score: float) -> DecisionLabel:
        """基于校准双阈值决策：低于 reject 判不匹配，达到 accept 判匹配，其余区间转人工复核。"""
        if not np.isfinite(cosine_score) or not -1 <= cosine_score <= 1:
            raise ValueError("余弦分数必须是 [-1, 1] 内的有限值。")
        if cosine_score < self.reject_threshold:
            return "REJECT_MISMATCH"
        if cosine_score >= self.accept_threshold:
            return "ACCEPT_MATCH"
        return "MANUAL_REVIEW"

    def enroll_driver_from_waveforms(
        self,
        driver_id: str,
        waveforms: list[np.ndarray],
        *,
        sample_rate: int | None = None,
    ) -> EnrollDriverResponse:
        """基于一条或多条司机干净语音注册 192 维声纹模板。

        远程服务降级（fallback 模式）期间禁止注册：以 fallback 坐标系注册的
        模板在主服务恢复后成孤儿且永久不可用，必须等恢复后重新注册。
        """
        if not waveforms:
            raise AudioValidationError("请至少提供一条司机独立说话的录音。")
        min_samples = int(self.settings.min_speech_seconds * self.settings.sample_rate)
        embeddings: list[np.ndarray] = []
        used_encoder_id: str | None = None
        used_campp_mode = self.campp.mode
        for raw_wav in waveforms:
            wav = self._validate_waveform(raw_wav, min_samples=min_samples, sample_rate=sample_rate)
            evidence, _, _ = self._evidence_window(wav, 0.0, len(wav) / self.settings.sample_rate)
            if np.std(evidence) < 1e-5:
                raise AudioValidationError("注册音频证据窗口缺少有效语音或能量过低。")
            vec, mode, enc_id = self.campp.extract_waveform_with_meta(
                evidence,
                sample_rate=self.settings.sample_rate,
                log_mel=None if self.campp.requires_waveform else self._extract_mel(evidence),
            )
            if is_fallback_mode(mode):
                raise ModelLoadError(
                    "主声纹服务当前不可用（已降级至备用编码器），禁止在此期间注册声纹模板；"
                    "以备用坐标系注册的模板在主服务恢复后将不可用。请待主服务恢复后重新注册。"
                )
            if enc_id != self._primary_encoder_id():
                raise ModelLoadError(
                    "注册提取的编码器与主编码器不一致，禁止注册跨坐标系模板；"
                    "请待主声纹服务恢复后重新注册。"
                )
            if used_encoder_id is not None and enc_id != used_encoder_id:
                raise ModelLoadError("注册过程中编码器发生变化，禁止混合不同向量空间。")
            used_encoder_id = enc_id
            used_campp_mode = mode
            embeddings.append(vec)
        count, version = self.store.enroll_driver(
            driver_id, embeddings, encoder_id=used_encoder_id or self._primary_encoder_id()
        )
        return EnrollDriverResponse(
            driver_id=driver_id,
            embedding_dim=self.campp.embedding_dim,
            sample_count=count,
            template_version=version,
            campp_mode=used_campp_mode,
        )

    def enroll_driver_from_bytes(
        self, driver_id: str, audio_items: list[tuple[str, bytes]]
    ) -> EnrollDriverResponse:
        """通过 FFmpeg 解码上传音频并注册司机声纹模板。"""
        waveforms = [
            decode_audio_bytes(
                raw,
                filename=fname,
                sample_rate=self.settings.sample_rate,
                ffmpeg_bin=self.settings.ffmpeg_bin,
                max_file_mb=self.settings.max_audio_file_mb,
                max_duration_seconds=self.settings.max_audio_duration_seconds,
                timeout_seconds=self.settings.ffmpeg_timeout_seconds,
                backend=self.settings.audio_decoder_backend,
            )
            for fname, raw in audio_items
        ]
        return self.enroll_driver_from_waveforms(driver_id, waveforms)

    def verify_segment_waveform(
        self,
        *,
        driver_id: str,
        waveform: np.ndarray,
        start_sec: float = 0.0,
        end_sec: float | None = None,
        create_review_ticket: bool = True,
        sample_rate: int | None = None,
    ) -> SegmentVerificationResult:
        """对单个非重叠语音片段执行：Log-Mel -> TinyAudioCNN 过滤 -> CAM++ 核验 -> 双阈值决策。"""
        wav = self._validate_waveform(waveform, sample_rate=sample_rate)
        actual_end = start_sec + len(wav) / self.settings.sample_rate
        if not math.isfinite(start_sec) or start_sec < 0:
            raise AudioValidationError("start_sec 无效。")
        if end_sec is not None and (
            not math.isfinite(end_sec) or end_sec <= start_sec or abs(end_sec - actual_end) > 0.05
        ):
            raise AudioValidationError("end_sec 与波形实际时长不一致。")
        template_vec, _, expected_encoder_id = self._template(driver_id)
        result, _, _ = self._verify_window(
            driver_id=driver_id,
            template_vec=template_vec,
            expected_encoder_id=expected_encoder_id,
            waveform=wav,
            start_sec=start_sec,
            end_sec=end_sec
            if end_sec is not None
            else start_sec + len(wav) / self.settings.sample_rate,
            create_review_ticket=create_review_ticket,
            persist_ticket=create_review_ticket,
        )
        return result

    def _verify_window(
        self,
        *,
        driver_id: str,
        template_vec: np.ndarray,
        expected_encoder_id: str,
        waveform: np.ndarray,
        start_sec: float,
        end_sec: float,
        create_review_ticket: bool,
        persist_ticket: bool = True,
        precomputed_mel: np.ndarray | None = None,
        precomputed_nat_prob: float | None = None,
        precomputed_filter_ms: float = 0.0,
    ) -> tuple[SegmentVerificationResult, str | None, str | None]:
        """返回 (片段结果, 本次 LLM 来源模式, 本次 CAM++ 模式)，汇总字段只用请求局部值。"""
        t0 = time.perf_counter()
        if precomputed_mel is not None and precomputed_nat_prob is not None:
            wav = waveform
            mel = precomputed_mel
            nat_prob = precomputed_nat_prob
        else:
            min_samples = int(self.settings.min_speech_seconds * self.settings.sample_rate)
            wav = self._validate_waveform(waveform, min_samples=min_samples)
            # 过滤器与声纹看同一段证据音频，报告时间戳即证据范围。
            wav, start_sec, end_sec = self._evidence_window(wav, start_sec, end_sec)
            mel = self._extract_mel(wav)
            nat_prob = self.predict_natural_speech_prob(mel)

        if nat_prob < self.settings.filter_threshold:
            return (
                SegmentVerificationResult(
                    driver_id=driver_id,
                    start_sec=start_sec,
                    end_sec=end_sec,
                    natural_speech_prob=round(nat_prob, 4),
                    passed_broadcast_filter=False,
                    cosine_similarity=None,
                    decision="FILTERED_NON_TARGET",
                    template_updated=False,
                    review_note="BROADCAST_FILTERED: 播报过滤器判定为非自然对话，未做声纹比对。",
                    latency_ms=round(
                        precomputed_filter_ms + (time.perf_counter() - t0) * 1000.0, 2
                    ),
                ),
                None,
                None,
            )

        emb, campp_mode, actual_encoder_id = self.campp.extract_waveform_with_meta(
            wav, sample_rate=self.settings.sample_rate, log_mel=mel
        )
        if actual_encoder_id != expected_encoder_id:
            raise ModelLoadError(
                "推理期编码器坐标系与模板不一致（主声纹服务可能已降级），"
                "已中止跨空间声纹比对；请待主服务恢复后重试。"
            )
        # 浮点点积可能因舍入略超出单位区间，决策前不按显示精度四舍五入。
        cosine = float(np.clip(np.dot(emb, template_vec), -1.0, 1.0))
        fallback_score = is_fallback_mode(campp_mode)
        if fallback_score:
            # 阈值按主编码器分数分布校准，fallback 分数分布不同：
            # 不套用主阈值作接受/拒绝判定，一律降级人工复核并明确标注。
            decision: DecisionLabel = "MANUAL_REVIEW"
        else:
            decision = self.classify_cosine_score(cosine)

        ticket_id: str | None = None
        review_note: str | None = None
        llm_mode: str | None = None
        if decision == "MANUAL_REVIEW" and create_review_ticket:
            review_note, llm_mode = self.review_llm.generate_review_note_with_source(
                driver_id=driver_id,
                cosine_similarity=cosine,
                natural_speech_prob=nat_prob,
                reject_threshold=self.reject_threshold,
                accept_threshold=self.accept_threshold,
            )
            if fallback_score:
                review_note = (
                    "FALLBACK_SCORE: 本次分数由降级备用编码器产生，未套用主编码器"
                    f"校准阈值，须人工复核。{review_note}"
                )
            review_note = (review_note or "")[:MAX_AI_NOTE_LENGTH]
            if persist_ticket:
                ticket = self.store.create_review_ticket(
                    driver_id=driver_id,
                    cosine_similarity=cosine,
                    natural_speech_prob=nat_prob,
                    ai_note=review_note,
                )
                ticket_id = ticket.ticket_id
        elif fallback_score:
            review_note = (
                "FALLBACK_SCORE: 本次分数由降级备用编码器产生，未套用主编码器"
                "校准阈值，已降级人工复核。"
            )

        # 核验只写复核工单。用待测片段更新模板会把乘客的声音带入后续比对。
        return (
            SegmentVerificationResult(
                driver_id=driver_id,
                start_sec=start_sec,
                end_sec=end_sec,
                natural_speech_prob=round(nat_prob, 4),
                passed_broadcast_filter=True,
                cosine_similarity=cosine,
                decision=decision,
                template_updated=False,
                review_ticket_id=ticket_id,
                review_note=review_note,
                latency_ms=round(
                    precomputed_filter_ms + (time.perf_counter() - t0) * 1000.0, 2
                ),
            ),
            llm_mode,
            campp_mode,
        )

    def _no_window_result(
        self,
        *,
        driver_id: str,
        duration_sec: float,
        intervals: list[SpeechInterval],
        overlaps: list[SpeechInterval],
    ) -> SegmentVerificationResult:
        """无可核验窗口时按原因码区分，不一律报 FILTERED_NON_TARGET。

        原因码写入 review_note 前缀（schema 无专用字段）。除确无语音外，
        其余情况降级人工复核并建工单，不把“证据不足”说成“非目标说话人”。
        """
        min_sec = self.settings.min_speech_seconds
        if duration_sec < min_sec:
            code, decision = "TOO_SHORT", "MANUAL_REVIEW"
            detail = f"录音时长 {duration_sec:.3f}s 短于最短语音 {min_sec:.3f}s，证据不足。"
        elif not intervals:
            code, decision = "NO_SPEECH_DETECTED", "FILTERED_NON_TARGET"
            detail = "VAD 未检出语音区间，未做声纹比对。"
        elif overlaps and all(
            any(ov.start_sec <= iv.start_sec and ov.end_sec >= iv.end_sec for ov in overlaps)
            for iv in intervals
        ):
            code, decision = "ALL_OVERLAP", "MANUAL_REVIEW"
            detail = "检出的语音全部位于多人重叠区间内，无单人片段可核验。"
        elif overlaps:
            code, decision = "SPEECH_TOO_SHORT_AFTER_OVERLAP", "MANUAL_REVIEW"
            detail = "扣除多人重叠区间后，剩余单人语音均短于最短语音时长。"
        else:
            code, decision = "SPEECH_TOO_SHORT", "MANUAL_REVIEW"
            detail = "检出的语音区间均短于最短语音时长，无足够证据核验。"
        return SegmentVerificationResult(
            driver_id=driver_id,
            start_sec=0.0,
            end_sec=duration_sec,
            natural_speech_prob=0.0,
            passed_broadcast_filter=False,
            cosine_similarity=None,
            decision=decision,  # type: ignore[arg-type]
            template_updated=False,
            review_note=f"{code}: {detail}",
        )

    def _verify_recording(
        self,
        driver_id: str,
        waveform: np.ndarray,
        *,
        overlaps: list[SpeechInterval],
        create_review_ticket: bool,
    ) -> RecordingVerificationResponse:
        """文件与 HTTP 入口共享切分和推理；所有窗口完整推理后再单事务原子写入复核工单。"""
        wav = self._validate_waveform(waveform)
        sample_rate = self.settings.sample_rate
        duration_sec = len(wav) / sample_rate
        for ov in overlaps:
            if (
                not math.isfinite(ov.start_sec)
                or not math.isfinite(ov.end_sec)
                or ov.start_sec < 0
                or ov.end_sec <= ov.start_sec
                or ov.end_sec > duration_sec + 0.05
            ):
                raise AudioValidationError("多人重叠区间超出录音实际时长或无效。")
        # 请求开始时快照各适配器模式；汇总只用本次请求实际观测值，
        # 不在事后读共享可变状态，避免并发请求张冠李戴。
        vad_mode_snapshot = self.vad.mode
        campp_mode_snapshot = self.campp.mode
        review_llm_mode_snapshot = self.review_llm.mode
        template, version, expected_encoder_id = self._template(driver_id)
        intervals = self.vad.detect_speech(wav, sample_rate=sample_rate)
        windows = list(
            verification_windows(
                intervals,
                overlaps,
                samples=len(wav),
                sample_rate=sample_rate,
                min_seconds=self.settings.min_speech_seconds,
                max_seconds=self.settings.segment_seconds,
            )
        )
        results: list[SegmentVerificationResult] = []
        pending_ticket_indices: list[int] = []
        pending_ticket_payloads: list[dict[str, object]] = []
        observed_llm_modes: list[str] = []
        observed_campp_modes: list[str] = []

        if len(windows) > 1:
            min_samples = int(self.settings.min_speech_seconds * sample_rate)
            prepared: list[tuple[np.ndarray, float, float, np.ndarray, float]] = []
            for left, right in windows:
                t_prep = time.perf_counter()
                seg_wav = self._validate_waveform(wav[left:right], min_samples=min_samples)
                seg_wav, s_sec, e_sec = self._evidence_window(
                    seg_wav, left / sample_rate, right / sample_rate
                )
                seg_mel = self._extract_mel(seg_wav)
                prepared.append(
                    (seg_wav, s_sec, e_sec, seg_mel, (time.perf_counter() - t_prep) * 1000.0)
                )
            t_flt = time.perf_counter()
            nat_probs = self._predict_natural_speech_probs_batch([item[3] for item in prepared])
            per_win_flt_ms = ((time.perf_counter() - t_flt) * 1000.0) / len(prepared)
            window_iter = [
                (seg_wav, s_sec, e_sec, seg_mel, prob, prep_ms + per_win_flt_ms)
                for (seg_wav, s_sec, e_sec, seg_mel, prep_ms), prob in zip(
                    prepared, nat_probs, strict=True
                )
            ]
        else:
            window_iter = [
                (wav[left:right], left / sample_rate, right / sample_rate, None, None, 0.0)
                for left, right in windows
            ]

        for seg_wav, s_sec, e_sec, seg_mel, nat_prob, flt_ms in window_iter:
            seg_result, llm_mode, campp_mode = self._verify_window(
                driver_id=driver_id,
                waveform=seg_wav,
                template_vec=template,
                expected_encoder_id=expected_encoder_id,
                start_sec=s_sec,
                end_sec=e_sec,
                create_review_ticket=create_review_ticket,
                persist_ticket=False,
                precomputed_mel=seg_mel,
                precomputed_nat_prob=nat_prob,
                precomputed_filter_ms=flt_ms,
            )
            if llm_mode is not None:
                observed_llm_modes.append(llm_mode)
            if campp_mode is not None:
                observed_campp_modes.append(campp_mode)
            if create_review_ticket and seg_result.decision == "MANUAL_REVIEW":
                pending_ticket_indices.append(len(results))
                pending_ticket_payloads.append(
                    {
                        "driver_id": driver_id,
                        # 无有效分数的复核单以 0.0 占位，原因见 ai_note 原因码。
                        "cosine_similarity": (
                            seg_result.cosine_similarity
                            if seg_result.cosine_similarity is not None
                            else 0.0
                        ),
                        "natural_speech_prob": seg_result.natural_speech_prob,
                        "ai_note": seg_result.review_note or "",
                    }
                )
            results.append(seg_result)

        if not windows:
            no_window = self._no_window_result(
                driver_id=driver_id,
                duration_sec=len(wav) / sample_rate,
                intervals=intervals,
                overlaps=overlaps,
            )
            if create_review_ticket and no_window.decision == "MANUAL_REVIEW":
                pending_ticket_indices.append(0)
                pending_ticket_payloads.append(
                    {
                        "driver_id": driver_id,
                        "cosine_similarity": 0.0,
                        "natural_speech_prob": 0.0,
                        "ai_note": no_window.review_note or "",
                    }
                )
            results.append(no_window)

        # 所有窗口均推理无异常后，单次 SQLite 事务批量落库复核工单，避免中途失败留下半成品工单
        if pending_ticket_payloads:
            created_tickets = self.store.create_review_tickets_batch(pending_ticket_payloads)
            for idx, ticket in zip(pending_ticket_indices, created_tickets, strict=True):
                results[idx].review_ticket_id = ticket.ticket_id

        if observed_llm_modes:
            # 本轮若任意窗口发生回退则准确反映 mock_fallback，否则记录实际远端/本地模式
            if "mock_fallback" in observed_llm_modes:
                actual_review_llm_mode = "mock_fallback"
            else:
                actual_review_llm_mode = observed_llm_modes[-1]
        else:
            actual_review_llm_mode = review_llm_mode_snapshot

        if observed_campp_modes:
            fallback_modes = [m for m in observed_campp_modes if is_fallback_mode(m)]
            actual_campp_mode = fallback_modes[-1] if fallback_modes else observed_campp_modes[-1]
        else:
            actual_campp_mode = campp_mode_snapshot

        passed = sum(r.passed_broadcast_filter for r in results)
        # 汇总仅表示“录音内是否有匹配段”。乘客不匹配与司机匹配可以同时存在。
        # 保留每个片段的结果和复核工单，不能用汇总值代替行程级身份判定。
        labels = {r.decision for r in results}
        overall: DecisionLabel = "FILTERED_NON_TARGET"
        if "ACCEPT_MATCH" in labels:
            overall = "ACCEPT_MATCH"
        elif "MANUAL_REVIEW" in labels:
            overall = "MANUAL_REVIEW"
        elif "REJECT_MISMATCH" in labels:
            overall = "REJECT_MISMATCH"
        return RecordingVerificationResponse(
            driver_id=driver_id,
            total_duration_sec=len(wav) / sample_rate,
            vad_segments_count=len(intervals),
            passed_filter_count=passed,
            filtered_out_count=len(results) - passed,
            overall_decision=overall,
            segments=results,
            vad_mode=vad_mode_snapshot,
            campp_mode=actual_campp_mode,
            review_llm_mode=actual_review_llm_mode,
            total_latency_ms=0.0,
            template_version=version,
            excluded_overlap_count=sum(
                any(iv.start_sec < ov.end_sec and iv.end_sec > ov.start_sec for iv in intervals)
                for ov in overlaps
            ),
        )

    def verify_segment_file(
        self,
        *,
        driver_id: str,
        audio_path: Path,
        create_review_ticket: bool = False,
        decoder_backend: DecoderBackend | None = None,
        overlap_intervals: list[SpeechInterval] | None = None,
    ) -> SegmentVerificationResult:
        """单文件核验/性能评测入口。默认不写复核工单，避免单结果接口暗中产生多张不可见工单。"""
        start = time.perf_counter()
        waveform, decoder_used = decode_audio_with_metadata(
            audio_path,
            sample_rate=self.settings.sample_rate,
            ffmpeg_bin=self.settings.ffmpeg_bin,
            max_file_mb=self.settings.max_audio_file_mb,
            max_duration_seconds=self.settings.max_audio_duration_seconds,
            timeout_seconds=self.settings.ffmpeg_timeout_seconds,
            backend=decoder_backend or self.settings.audio_decoder_backend,
        )
        # 兼容既有评测代码的事后读取；本请求结论不依赖该共享字段。
        self.last_decoder_used = decoder_used
        recording = self._verify_recording(
            driver_id,
            waveform,
            overlaps=overlap_intervals or [],
            create_review_ticket=create_review_ticket,
        )
        if recording.segments:
            priority = {
                "ACCEPT_MATCH": 3,
                "MANUAL_REVIEW": 2,
                "REJECT_MISMATCH": 1,
                "FILTERED_NON_TARGET": 0,
            }
            chosen = max(
                recording.segments,
                key=lambda r: (
                    priority.get(r.decision, 0),
                    r.cosine_similarity if r.cosine_similarity is not None else -2.0,
                ),
            )
            ticket_ids = [
                r.review_ticket_id for r in recording.segments if r.review_ticket_id
            ]
            if len(ticket_ids) > 1:
                chosen.review_note = (
                    f"{chosen.review_note or ''} 本录音共建复核工单: {', '.join(ticket_ids)}。"
                )[:MAX_AI_NOTE_LENGTH]
        else:
            chosen = SegmentVerificationResult(
                driver_id=driver_id,
                start_sec=0,
                end_sec=recording.total_duration_sec,
                natural_speech_prob=0,
                passed_broadcast_filter=False,
                decision="FILTERED_NON_TARGET",
                review_note="NO_WINDOW: 无可核验窗口。",
            )
        chosen.latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return chosen

    def verify_recording_bytes(
        self,
        *,
        driver_id: str,
        raw_bytes: bytes,
        filename: str = "trip.wav",
        overlap_intervals: list[SpeechInterval] | None = None,
        create_review_ticket: bool = True,
    ) -> RecordingVerificationResponse:
        """保留全部可比对片段及其在原始录音中的起止时间。"""
        start = time.perf_counter()
        waveform = decode_audio_bytes(
            raw_bytes,
            filename=filename,
            sample_rate=self.settings.sample_rate,
            ffmpeg_bin=self.settings.ffmpeg_bin,
            max_file_mb=self.settings.max_audio_file_mb,
            max_duration_seconds=self.settings.max_audio_duration_seconds,
            timeout_seconds=self.settings.ffmpeg_timeout_seconds,
            backend=self.settings.audio_decoder_backend,
        )
        recording = self._verify_recording(
            driver_id,
            waveform,
            overlaps=overlap_intervals or [],
            create_review_ticket=create_review_ticket,
        )
        recording.total_latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return recording
