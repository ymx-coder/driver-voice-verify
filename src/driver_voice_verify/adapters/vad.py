"""Silero VAD 的 ONNX 推理和离线声学基线。两条路径都仅负责标出有语音的区间。"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from driver_voice_verify.config import Settings
from driver_voice_verify.exceptions import AudioValidationError, ModelLoadError
from driver_voice_verify.schemas import SpeechInterval

logger = logging.getLogger("driver_voice_verify.adapters.vad")


class VADAdapter(ABC):
    """语音活动检测（VAD）统一接口。"""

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
    """

    def __init__(
        self,
        *,
        frame_ms: float = 30.0,
        min_speech_sec: float = 0.40,
        min_silence_sec: float = 0.30,
        max_segment_sec: float = 3.0,
    ) -> None:
        self.mode = "offline_mock"
        self._frame_ms = frame_ms
        self._min_speech_sec = min_speech_sec
        self._min_silence_sec = min_silence_sec
        self._max_segment_sec = max_segment_sec

    def detect_speech(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
    ) -> list[SpeechInterval]:
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        total_sec = len(wav) / float(sample_rate)
        if total_sec < self._min_speech_sec:
            return []

        frame_len = max(1, int(sample_rate * self._frame_ms / 1000.0))
        n_frames = len(wav) // frame_len
        if n_frames == 0:
            return []

        trimmed = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(trimmed**2, axis=1) + 1e-10)
        zcr = np.mean(np.abs(np.diff(np.signbit(trimmed).astype(np.int8), axis=1)), axis=1)

        # 自适应底噪门限（兼容不同车厢路噪水平）
        noise_floor = float(np.percentile(rms, 15))
        peak_rms = float(np.percentile(rms, 95))
        threshold = max(noise_floor * 2.1, peak_rms * 0.14, 0.012)
        active = (rms >= threshold) & (zcr <= 0.45)

        min_silence_frames = max(1, int(self._min_silence_sec / (self._frame_ms / 1000.0)))
        min_speech_frames = max(1, int(self._min_speech_sec / (self._frame_ms / 1000.0)))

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

        # 若整段短音频本身即是一条活跃语段，兜底返回整段
        if not intervals and peak_rms >= 0.015:
            return [SpeechInterval(start_sec=0.0, end_sec=round(total_sec, 3), confidence=0.85)]

        # 过长语音段按 3 秒窗口切分，便于逐段过滤与声纹核验
        results: list[SpeechInterval] = []
        frame_sec = self._frame_ms / 1000.0
        for s_idx, e_idx in intervals:
            s_t = s_idx * frame_sec
            e_t = min(total_sec, e_idx * frame_sec)
            seg_conf = float(np.clip(np.mean(rms[s_idx:e_idx]) / max(peak_rms, 1e-5), 0.5, 0.99))
            cur = s_t
            while e_t - cur > self._max_segment_sec + 0.35:
                results.append(
                    SpeechInterval(
                        start_sec=round(cur, 3),
                        end_sec=round(cur + self._max_segment_sec, 3),
                        confidence=round(seg_conf, 3),
                    )
                )
                cur += self._max_segment_sec
            if e_t - cur >= self._min_speech_sec:
                results.append(
                    SpeechInterval(
                        start_sec=round(cur, 3),
                        end_sec=round(e_t, 3),
                        confidence=round(seg_conf, 3),
                    )
                )
        return results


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
        self._fallback = fallback or OfflineAcousticVAD()
        self._session = None
        self._min_speech_sec = min_speech_sec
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
            if {i.name for i in session.get_inputs()} != {"input", "state", "sr"}:
                raise ValueError("Silero 输入签名不匹配。")
            self._session = session
            self.mode = "silero_onnx"
        except Exception as exc:
            if strict:
                raise ModelLoadError(f"Silero VAD 权重加载失败，请检查 {onnx_path.name}。") from exc
            logger.warning("Silero VAD 加载失败，启用离线备用模型。")
            self.mode = "offline_mock_fallback"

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
            probabilities.append(prob)
        return probabilities

    def detect_speech(
        self, waveform: np.ndarray, *, sample_rate: int = 16000
    ) -> list[SpeechInterval]:
        if self._session is None:
            return self._fallback.detect_speech(waveform, sample_rate=sample_rate)
        if sample_rate != 16000:
            raise AudioValidationError("当前 Silero VAD 适配器需要 16 kHz PCM。")
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        try:
            probs = self._probabilities(wav)
        except Exception as exc:
            raise ModelLoadError("Silero VAD 推理失败。") from exc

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
    """显式指定 ONNX 或权重路径时，禁止模型故障静默改变评测口径。"""
    if settings.vad_mode == "onnx" or (
        settings.vad_mode == "auto" and settings.silero_vad_onnx_path.strip()
    ):
        return SileroOnnxVAD(
            Path(settings.silero_vad_onnx_path),
            strict=True,
            min_speech_sec=settings.min_speech_seconds,
        )
    return OfflineAcousticVAD(
        min_speech_sec=settings.min_speech_seconds,
        max_segment_sec=settings.segment_seconds,
    )
