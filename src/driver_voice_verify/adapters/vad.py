"""Silero VAD 的 ONNX 推理和离线声学基线。两条路径都仅负责标出有语音的区间。"""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from driver_voice_verify.audio.features import validate_waveform_array
from driver_voice_verify.config import Settings
from driver_voice_verify.exceptions import ModelLoadError
from driver_voice_verify.schemas import SpeechInterval

logger = logging.getLogger("driver_voice_verify.adapters.vad")


def _validate_vad_params(**params: float) -> None:
    for name, value in params.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
            raise ValueError(f"{name} 必须为有限值，收到 {value!r}。")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} 必须为有限值，收到 {value!r}。")


class VADAdapter(ABC):
    """语音活动检测（VAD）统一接口。输入契约：16 kHz 单声道浮点 PCM，幅度 [-1, 1]。"""

    mode: str = "offline_mock"

    @abstractmethod
    def detect_speech(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
    ) -> list[SpeechInterval]:
        """检测录音中的所有语音区间（含自然对话与导航播报）。"""


class OfflineAcousticVAD(VADAdapter):
    """离线声学 VAD 回退器（短时能量 + 过零率 + 状态机平滑）。

    能量门限只用于本地演示，不区分说话人或判断是否为导航。
    max_segment_sec 为 None 时不切分长段（交由 verification_windows 均分）；
    显式给出时把超长区间等分为不超过该上限的子区间，不丢尾段。
    """

    def __init__(
        self,
        *,
        frame_ms: float = 30.0,
        min_speech_sec: float = 0.40,
        min_silence_sec: float = 0.30,
        max_segment_sec: float | None = None,
    ) -> None:
        _validate_vad_params(
            frame_ms=frame_ms, min_speech_sec=min_speech_sec, min_silence_sec=min_silence_sec
        )
        if frame_ms <= 0 or frame_ms > 1000:
            raise ValueError(f"frame_ms 必须属于 (0, 1000]，收到 {frame_ms!r}。")
        if min_speech_sec <= 0:
            raise ValueError(f"min_speech_sec 必须为正值，收到 {min_speech_sec!r}。")
        if min_silence_sec < 0:
            raise ValueError(f"min_silence_sec 不可为负，收到 {min_silence_sec!r}。")
        if max_segment_sec is not None:
            _validate_vad_params(max_segment_sec=max_segment_sec)
            if max_segment_sec < min_speech_sec:
                raise ValueError(
                    f"max_segment_sec ({max_segment_sec}) 不可小于 min_speech_sec "
                    f"({min_speech_sec})。"
                )
        self.mode = "offline_mock"
        self._frame_ms = float(frame_ms)
        self._min_speech_sec = float(min_speech_sec)
        self._min_silence_sec = float(min_silence_sec)
        self._max_segment_sec = None if max_segment_sec is None else float(max_segment_sec)

    def detect_speech(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
    ) -> list[SpeechInterval]:
        wav = validate_waveform_array(waveform, sample_rate=sample_rate, allow_empty=True)
        if len(wav) == 0:
            return []
        total_sec = len(wav) / float(sample_rate)
        if total_sec < self._min_speech_sec:
            return []

        frame_len = max(1, int(sample_rate * self._frame_ms / 1000.0))
        frame_sec = frame_len / float(sample_rate)
        n_frames = len(wav) // frame_len
        if n_frames == 0:
            return []

        trimmed = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1) + 1e-10)
        zcr = np.mean(np.abs(np.diff(np.signbit(trimmed).astype(np.int8), axis=1)), axis=1)

        # 自适应底噪门限（兼容不同车厢路噪水平）
        noise_floor = float(np.percentile(rms, 15))
        peak_rms = float(np.percentile(rms, 95))
        threshold = max(noise_floor * 2.1, peak_rms * 0.14, 0.012)
        active = (rms >= threshold) & (zcr <= 0.45)

        # 帧取整用四舍五入而非向上取整：0.40 s / 30 ms = 13.33 帧，
        # 向上取整到 14 帧会把有效最短语音抬高到 0.42 s，整段丢失。
        min_silence_frames = max(1, round(self._min_silence_sec / frame_sec))
        min_speech_frames = max(1, round(self._min_speech_sec / frame_sec))

        # 状态机合并短静音间隙
        intervals: list[tuple[int, int]] = []
        in_speech = False
        start_idx = 0
        silence_run = 0
        for i, flag in enumerate(active):
            if flag:
                if not in_speech:
                    in_speech = True
                    start_idx = i
                silence_run = 0
            elif in_speech:
                silence_run += 1
                if silence_run >= min_silence_frames:
                    end_idx = i - silence_run + 1
                    if end_idx - start_idx >= min_speech_frames:
                        intervals.append((start_idx, end_idx))
                    in_speech = False
                    silence_run = 0
        if in_speech:
            end_idx = n_frames - silence_run
            if end_idx - start_idx >= min_speech_frames:
                intervals.append((start_idx, end_idx))

        results: list[SpeechInterval] = []
        for s_idx, e_idx in intervals:
            s_t = round(s_idx * frame_sec, 3)
            # 区间延伸到最后一帧时，尾部不足一帧的采样也属于该区间，
            # 结束时间按录音实际长度计，避免 0.40-0.419 s 整段被帧取整吞掉。
            e_t = round(total_sec if e_idx >= n_frames else e_idx * frame_sec, 3)
            # 半帧容差：帧量化本身带来 ±半帧不确定度，不据此丢弃临界片段。
            if e_t - s_t < self._min_speech_sec - frame_sec / 2.0:
                continue
            seg_conf = float(np.clip(np.mean(rms[s_idx:e_idx]) / max(peak_rms, 1e-5), 0.5, 0.99))
            results.append(
                SpeechInterval(
                    start_sec=s_t,
                    end_sec=e_t,
                    confidence=round(seg_conf, 3),
                )
            )

        # 若整段短音频本身即是一条活跃语段，兜底返回整段
        if not results and peak_rms >= 0.015:
            results = [SpeechInterval(start_sec=0.0, end_sec=round(total_sec, 3), confidence=0.85)]

        if self._max_segment_sec is not None:
            results = self._cap_segment_length(results)
        return results

    def _cap_segment_length(self, intervals: list[SpeechInterval]) -> list[SpeechInterval]:
        """把超过 max_segment_sec 的区间等分到上限以内；等分后低于最短语音则不切。"""
        assert self._max_segment_sec is not None
        capped: list[SpeechInterval] = []
        for iv in intervals:
            duration = iv.end_sec - iv.start_sec
            if duration <= self._max_segment_sec:
                capped.append(iv)
                continue
            parts = math.ceil(duration / self._max_segment_sec)
            if duration / parts < self._min_speech_sec:
                capped.append(iv)
                continue
            step = duration / parts
            for index in range(parts):
                capped.append(
                    SpeechInterval(
                        start_sec=round(iv.start_sec + step * index, 3),
                        end_sec=round(iv.start_sec + step * (index + 1), 3),
                        confidence=iv.confidence,
                    )
                )
        return capped


class SileroOnnxVAD(VADAdapter):
    """16 kHz Silero v6。每次调用独立维护上下文和 LSTM 状态，可并发处理多条录音。"""

    def __init__(
        self,
        onnx_path: Path,
        fallback: OfflineAcousticVAD | None = None,
        *,
        strict: bool = False,
        min_speech_sec: float = 0.4,
    ) -> None:
        _validate_vad_params(min_speech_sec=min_speech_sec)
        if min_speech_sec <= 0:
            raise ValueError(f"min_speech_sec 必须为正值，收到 {min_speech_sec!r}。")
        self._fallback = fallback or OfflineAcousticVAD(min_speech_sec=min_speech_sec)
        self._session = None
        self._strict = strict
        self._min_speech_sec = float(min_speech_sec)
        try:
            import onnxruntime as ort

            if not onnx_path.is_file():
                raise FileNotFoundError(onnx_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._validate_signature(session)
            self._probe(session)
            self._session = session
            self.mode = "silero_onnx"
        except Exception as exc:
            if strict:
                raise ModelLoadError(f"Silero VAD 权重加载失败，请检查 {onnx_path.name}。") from exc
            logger.warning("Silero VAD 加载失败，启用离线备用模型。")
            self.mode = "offline_mock_fallback"

    @staticmethod
    def _validate_signature(session: object) -> None:
        """校验输入名、形状与类型。旧版/异形 state 只查名字会加载成功、每次推理才抛错。"""
        inputs = {i.name: i for i in session.get_inputs()}  # type: ignore[attr-defined]
        if set(inputs) != {"input", "state", "sr"}:
            raise ValueError("Silero 输入签名不匹配。")

        def _dim_ok(dim: object, expected: int) -> bool:
            return dim == expected or isinstance(dim, str) or dim is None

        inp = inputs["input"]
        if inp.type != "tensor(float)" or len(inp.shape) != 2 or not _dim_ok(inp.shape[1], 576):
            raise ValueError(
                f"Silero input 须为 tensor(float) [batch, 576]，实际 {inp.type} {inp.shape}。"
            )
        state = inputs["state"]
        if (
            state.type != "tensor(float)"
            or len(state.shape) != 3
            or not _dim_ok(state.shape[0], 2)
            or not _dim_ok(state.shape[2], 128)
        ):
            raise ValueError(
                f"Silero state 须为 tensor(float) [2, batch, 128]，实际 {state.type} {state.shape}。"
            )
        sr = inputs["sr"]
        if sr.type != "tensor(int64)" or len(sr.shape) not in (0, 1):
            raise ValueError(f"Silero sr 须为 tensor(int64) 标量，实际 {sr.type} {sr.shape}。")
        outputs = session.get_outputs()  # type: ignore[attr-defined]
        if len(outputs) < 2:
            raise ValueError("Silero 输出须包含概率与新 state 两项。")

    @staticmethod
    def _probe(session: object) -> None:
        """加载期探活推理：签名看着对但实际跑不通的模型在启动期就暴露并走 fallback。"""
        state = np.zeros((2, 1, 128), dtype=np.float32)
        outputs = session.run(  # type: ignore[attr-defined]
            None,
            {
                "input": np.zeros((1, 576), dtype=np.float32),
                "state": state,
                "sr": np.array(16000, dtype=np.int64),
            },
        )
        prob = float(np.asarray(outputs[0], dtype=np.float64).item())
        new_state = np.asarray(outputs[1])
        if not 0.0 <= prob <= 1.0:
            raise ValueError("Silero 探活输出无效语音概率。")
        if new_state.shape != (2, 1, 128) or not np.isfinite(new_state).all():
            raise ValueError("Silero 探活输出 state 形状/数值无效。")

    def _probabilities(self, wav: np.ndarray) -> list[float]:
        """每步携带 64 个历史采样点及 512 个新点，末帧补零后再按原长度裁切。"""
        assert self._session is not None
        state = np.zeros((2, 1, 128), dtype=np.float32)
        sr = np.array(16000, dtype=np.int64)
        padded = np.pad(wav, (64, -wav.size % 512))
        probabilities: list[float] = []
        for i in range(0, wav.size, 512):
            inputs = {"input": padded[None, i : i + 576], "state": state, "sr": sr}
            out, state = self._session.run(None, inputs)
            prob = float(out.item())
            if not 0 <= prob <= 1:
                raise ValueError("Silero 输出无效语音概率。")
            if np.asarray(state).shape != (2, 1, 128):
                raise ValueError("Silero 输出 state 形状无效。")
            probabilities.append(prob)
        return probabilities

    def detect_speech(
        self, waveform: np.ndarray, *, sample_rate: int = 16000
    ) -> list[SpeechInterval]:
        # 先校验契约再委托 fallback，44.1 kHz/int16 量纲不因降级被静默接受。
        wav = validate_waveform_array(waveform, sample_rate=sample_rate, allow_empty=True)
        if len(wav) == 0:
            return []
        if self._session is None:
            return self._fallback.detect_speech(wav, sample_rate=sample_rate)
        try:
            probs = self._probabilities(wav)
        except Exception as exc:
            if self._strict:
                raise ModelLoadError("Silero VAD 推理失败。") from exc
            logger.warning("Silero VAD 推理失败，本次整段回退离线 VAD。")
            self._session = None
            self.mode = "offline_mock_fallback"
            return self._fallback.detect_speech(wav, sample_rate=sample_rate)

        # 进入语音与退出语音使用不同阈值，保留句中短暂停顿，避免截掉最后几个音节。
        intervals: list[SpeechInterval] = []
        start: int | None = None
        tail = 0
        for i, prob in enumerate(probs):
            if start is None:
                if prob < 0.5:
                    continue
                start = i
            if prob >= 0.35:
                tail = i + 1
            if i + 1 - tail < 4 and i + 1 < len(probs):
                continue
            end = min(len(wav), tail * 512)
            if end - start * 512 >= self._min_speech_sec * sample_rate:
                intervals.append(
                    SpeechInterval(
                        start_sec=start * 512 / sample_rate,
                        end_sec=end / sample_rate,
                        confidence=float(np.mean(probs[start:tail])),
                    )
                )
            start = None
        return intervals


def create_vad_adapter(settings: Settings) -> VADAdapter:
    """显式指定 ONNX 或权重路径时禁止静默降级；生产环境禁止退化到离线能量 VAD。"""
    if settings.vad_mode == "onnx" or (
        settings.vad_mode == "auto" and settings.silero_vad_onnx_path.strip()
    ):
        return SileroOnnxVAD(
            Path(settings.silero_vad_onnx_path),
            strict=True,
            min_speech_sec=settings.min_speech_seconds,
        )
    if settings.app_env == "production":
        raise ModelLoadError(
            "生产环境禁止降级使用离线能量 VAD，请配置 SILERO_VAD_ONNX_PATH 并使用 Silero ONNX。"
        )
    return OfflineAcousticVAD(
        min_speech_sec=settings.min_speech_seconds,
        max_segment_sec=settings.segment_seconds,
    )
