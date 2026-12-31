"""车厢录音核验。注册是唯一写模板的入口，录音核验只读模板并按需建复核工单。"""

from __future__ import annotations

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
from driver_voice_verify.audio import (
    decode_audio_bytes,
    decode_audio_with_ffmpeg,
    extract_log_mel,
)
from driver_voice_verify.audio.ffmpeg_decoder import DecoderBackend
from driver_voice_verify.audio.intervals import verification_windows
from driver_voice_verify.config import Settings
from driver_voice_verify.exceptions import (
    AudioValidationError,
    DriverNotEnrolledError,
    ModelLoadError,
)
from driver_voice_verify.models import TinyAudioCNN
from driver_voice_verify.schemas import (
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
            settings.store_db_path, encryption_key=settings.template_encryption_key
        )

        # 两套阈值作用于同一份分数。固定阈值便于复现实验协议，校准阈值须与模型匹配。
        if use_calibrated_thresholds is None:
            use_calibrated_thresholds = settings.threshold_mode == "calibrated"
        if use_calibrated_thresholds:
            thresholds = load_calibrated_thresholds(
                settings.calibration_thresholds_path, encoder_id=self.campp.encoder_id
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
            filter_model = TinyAudioCNN()
            filter_model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        self.filter_model = filter_model.eval()
        self.filter_weights_loaded = True

    def _template(self, driver_id: str) -> tuple[np.ndarray, int]:
        entry = self.store.get_template(driver_id, encoder_id=self.campp.encoder_id)
        if entry is None:
            raise DriverNotEnrolledError(f"司机 {driver_id} 尚未注册声纹模板。")
        return entry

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
        tensor = torch.from_numpy(np.asarray(log_mel, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        return float(self.filter_model.predict_natural_speech_prob(tensor)[0].item())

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
        self, driver_id: str, waveforms: list[np.ndarray]
    ) -> EnrollDriverResponse:
        """基于一条或多条司机干净语音注册 192 维声纹模板。"""
        if not waveforms:
            raise AudioValidationError("请至少提供一条司机独立说话的录音。")
        embeddings = []
        for wav in waveforms:
            # 注册材料由调用方提供。拒绝静音、过短或损坏的输入，避免无效模板长期污染比对。
            if (
                len(wav) < self.settings.min_speech_seconds * self.settings.sample_rate
                or not np.isfinite(wav).all()
                or np.std(wav) < 1e-5
            ):
                raise AudioValidationError("注册音频缺少有效语音或时长过短。")
            embeddings.append(
                self.campp.extract_waveform(
                    wav,
                    sample_rate=self.settings.sample_rate,
                    log_mel=None if self.campp.requires_waveform else self._extract_mel(wav),
                )
            )
        count, version = self.store.enroll_driver(
            driver_id, embeddings, encoder_id=self.campp.encoder_id
        )
        return EnrollDriverResponse(
            driver_id=driver_id,
            embedding_dim=self.campp.embedding_dim,
            sample_count=count,
            template_version=version,
            campp_mode=self.campp.mode,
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
    ) -> SegmentVerificationResult:
        """对单个非重叠语音片段执行：Log-Mel -> TinyAudioCNN 过滤 -> CAM++ 核验 -> 双阈值决策。"""
        return self._verify_window(
            driver_id=driver_id,
            template_vec=self._template(driver_id)[0],
            waveform=waveform,
            start_sec=start_sec,
            end_sec=end_sec
            if end_sec is not None
            else start_sec + len(waveform) / self.settings.sample_rate,
            create_review_ticket=create_review_ticket,
        )

    def _verify_window(
        self,
        *,
        driver_id: str,
        template_vec: np.ndarray,
        waveform: np.ndarray,
        start_sec: float,
        end_sec: float,
        create_review_ticket: bool,
    ) -> SegmentVerificationResult:
        t0 = time.perf_counter()
        if len(waveform) < self.settings.min_speech_seconds * self.settings.sample_rate:
            raise AudioValidationError("核验片段过短。")
        mel = self._extract_mel(waveform)
        nat_prob = self.predict_natural_speech_prob(mel)

        if nat_prob < self.settings.filter_threshold:
            return SegmentVerificationResult(
                driver_id=driver_id,
                start_sec=start_sec,
                end_sec=end_sec,
                natural_speech_prob=round(nat_prob, 4),
                passed_broadcast_filter=False,
                cosine_similarity=None,
                decision="FILTERED_NON_TARGET",
                template_updated=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        emb = self.campp.extract_waveform(
            waveform, sample_rate=self.settings.sample_rate, log_mel=mel
        )
        # 浮点点积可能因舍入略超出单位区间，决策前不按显示精度四舍五入。
        cosine = float(np.clip(np.dot(emb, template_vec), -1.0, 1.0))
        decision = self.classify_cosine_score(cosine)

        ticket_id: str | None = None
        review_note: str | None = None
        if decision == "MANUAL_REVIEW" and create_review_ticket:
            review_note = self.review_llm.generate_review_note(
                driver_id=driver_id,
                cosine_similarity=cosine,
                natural_speech_prob=nat_prob,
                reject_threshold=self.reject_threshold,
                accept_threshold=self.accept_threshold,
            )
            ticket = self.store.create_review_ticket(
                driver_id=driver_id,
                cosine_similarity=cosine,
                natural_speech_prob=nat_prob,
                ai_note=review_note,
            )
            ticket_id = ticket.ticket_id

        # 核验只写复核工单。用待测片段更新模板会把乘客的声音带入后续比对。
        return SegmentVerificationResult(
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
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _verify_recording(
        self,
        driver_id: str,
        waveform: np.ndarray,
        *,
        overlaps: list[SpeechInterval],
        create_review_ticket: bool,
    ) -> RecordingVerificationResponse:
        """文件与 HTTP 入口共享切分和推理；空 VAD 结果不能绕过检测直接比对整条录音。"""
        sample_rate = self.settings.sample_rate
        template, version = self._template(driver_id)
        intervals = self.vad.detect_speech(waveform, sample_rate=sample_rate)
        windows = verification_windows(
            intervals,
            overlaps,
            samples=len(waveform),
            sample_rate=sample_rate,
            min_seconds=self.settings.min_speech_seconds,
            max_seconds=self.settings.segment_seconds,
        )
        results = [
            self._verify_window(
                driver_id=driver_id,
                waveform=waveform[left:right],
                template_vec=template,
                start_sec=left / sample_rate,
                end_sec=right / sample_rate,
                create_review_ticket=create_review_ticket,
            )
            for left, right in windows
        ]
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
            total_duration_sec=len(waveform) / sample_rate,
            vad_segments_count=len(intervals),
            passed_filter_count=passed,
            filtered_out_count=len(results) - passed,
            overall_decision=overall,
            segments=results,
            vad_mode=self.vad.mode,
            campp_mode=self.campp.mode,
            review_llm_mode=self.review_llm.mode,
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
        create_review_ticket: bool = True,
        decoder_backend: DecoderBackend | None = None,
        overlap_intervals: list[SpeechInterval] | None = None,
    ) -> SegmentVerificationResult:
        """单文件性能评测入口。遍历全部可用区间，返回相似度最高的代表片段及总耗时。"""
        start = time.perf_counter()
        waveform = decode_audio_with_ffmpeg(
            audio_path,
            sample_rate=self.settings.sample_rate,
            ffmpeg_bin=self.settings.ffmpeg_bin,
            max_file_mb=self.settings.max_audio_file_mb,
            max_duration_seconds=self.settings.max_audio_duration_seconds,
            timeout_seconds=self.settings.ffmpeg_timeout_seconds,
            backend=decoder_backend or self.settings.audio_decoder_backend,
        )
        recording = self._verify_recording(
            driver_id,
            waveform,
            overlaps=overlap_intervals or [],
            create_review_ticket=create_review_ticket,
        )
        if recording.segments:
            chosen = max(
                recording.segments,
                key=lambda r: r.cosine_similarity if r.cosine_similarity is not None else -2.0,
            )
        else:
            chosen = SegmentVerificationResult(
                driver_id=driver_id,
                start_sec=0,
                end_sec=recording.total_duration_sec,
                natural_speech_prob=0,
                passed_broadcast_filter=False,
                decision="FILTERED_NON_TARGET",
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
