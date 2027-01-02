"""3D-Speaker CAM++ 的输入特征，与 TinyAudioCNN 的 64 维 Log-Mel 分开。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from driver_voice_verify.exceptions import AudioValidationError, ModelLoadError


@lru_cache(maxsize=4)
def _fbank_options(sample_rate: int):
    import kaldi_native_fbank as knf

    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = sample_rate
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.snip_edges = False
    opts.frame_opts.dither = 0.0
    opts.frame_opts.window_type = "povey"
    opts.frame_opts.preemph_coeff = 0.97
    opts.mel_opts.num_bins = 80
    opts.mel_opts.high_freq = -400.0  # 相对 Nyquist 频率，16 kHz 时等于 7600 Hz
    return opts


def extract_campp_fbank(
    waveform: np.ndarray, *, sample_rate: int = 16000, normalize_samples: bool = True
) -> np.ndarray:
    """遵循 sherpa-onnx 的 3D-Speaker 特征约定，返回 (80, 帧数) 的 FBank。

    直接使用本段 PCM，避免把过滤器为凑足三秒复制的波形带入声纹比对。
    每段创建独立的特征流，片段之间不共享帧或均值。
    """
    try:
        import kaldi_native_fbank as knf
    except ImportError as exc:
        raise ModelLoadError("CAM++ ONNX 需要安装 kaldi-native-fbank。") from exc

    raw = np.asarray(waveform)
    if raw.ndim != 1 or raw.dtype.kind not in "fiu":
        raise AudioValidationError(
            f"CAM++ 要求一维实数单声道 PCM，收到 shape={raw.shape} dtype={raw.dtype}。"
        )
    if sample_rate != 16000 or len(raw) < 400:
        raise AudioValidationError("CAM++ 要求至少 25 ms、16 kHz 的有效单声道 PCM。")
    if raw.dtype == np.float32:
        if not np.isfinite(raw).all():
            raise AudioValidationError("CAM++ 要求至少 25 ms、16 kHz 的有效单声道 PCM。")
        if float(np.max(np.abs(raw))) > 1.001:
            raise AudioValidationError("CAM++ 波形幅度超出 [-1, 1] 契约，请先归一化。")
        wav = np.ascontiguousarray(raw)
    else:
        wav64 = raw.astype(np.float64)
        if not np.isfinite(wav64).all():
            raise AudioValidationError("CAM++ 要求至少 25 ms、16 kHz 的有效单声道 PCM。")
        if float(np.max(np.abs(wav64))) > 1.001:
            raise AudioValidationError("CAM++ 波形幅度超出 [-1, 1] 契约，请先归一化。")
        wav = np.ascontiguousarray(wav64, dtype=np.float32)
    stream = knf.OnlineFbank(_fbank_options(sample_rate))
    stream.accept_waveform(sample_rate, wav if normalize_samples else wav * 32768.0)
    stream.input_finished()
    n_frames = stream.num_frames_ready
    feats = np.empty((n_frames, 80), dtype=np.float32)
    for i in range(n_frames):
        feats[i] = stream.get_frame(i)
    feats -= feats.mean(axis=0, keepdims=True)
    return feats.T
