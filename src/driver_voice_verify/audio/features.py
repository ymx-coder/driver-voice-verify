"""Log-Mel 频谱特征提取与仅用于训练集的 SpecAugment 频谱增强。"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=8)
def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    """构建标准三角形 Mel 滤波器组矩阵，形状为 (n_mels, n_fft // 2 + 1)。"""
    if sample_rate <= 0 or n_fft <= 0 or n_mels <= 0:
        raise ValueError("sample_rate、n_fft 和 n_mels 必须为正整数。")
    upper_hz = min(fmax, sample_rate / 2.0)
    if fmin < 0.0 or fmin >= upper_hz:
        raise ValueError("频率范围 fmin/fmax 无效。")
    mel_min = float(_hz_to_mel(np.array([fmin]))[0])
    mel_max = float(_hz_to_mel(np.array([upper_hz]))[0])
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    # 使用真实 rFFT 频率栅格，避免奇数 n_fft 时最高 bin 频率错位
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        left_slope = (fft_freqs - left) / max(center - left, 1e-6)
        right_slope = (right - fft_freqs) / max(right - center, 1e-6)
        fbank[m] = np.maximum(0.0, np.minimum(left_slope, right_slope))
    return fbank


def pad_or_trim_waveform(waveform: np.ndarray, target_samples: int = 48000) -> np.ndarray:
    """将变长 VAD 语音片段对齐至固定窗口（采用循环平铺填充，避免尾部补零导致 CMVN 分布偏移）。"""
    wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if len(wav) == 0:
        return np.zeros(target_samples, dtype=np.float32)
    if len(wav) == target_samples:
        return wav
    if len(wav) > target_samples:
        start = (len(wav) - target_samples) // 2
        return wav[start : start + target_samples]
    return np.resize(wav, target_samples).astype(np.float32)


def extract_log_mel(
    waveform: np.ndarray,
    *,
    sample_rate: int = 16000,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 320,
    n_mels: int = 64,
    target_samples: int | None = 48000,
) -> np.ndarray:
    """从 16kHz 单声道波形提取标准化 Log-Mel 频谱，形状为 (n_mels, T)。"""
    if sample_rate <= 0 or n_mels <= 0:
        raise ValueError("sample_rate 和 n_mels 必须为正整数。")
    if win_length <= 0 or hop_length <= 0 or n_fft < win_length:
        raise ValueError(
            f"分帧参数须满足 n_fft >= win_length > 0 且 hop_length > 0，"
            f"收到 n_fft={n_fft}, win_length={win_length}, hop_length={hop_length}。"
        )
    if target_samples is not None and target_samples <= 0:
        raise ValueError("target_samples 必须为正整数或 None。")
    wav = (
        pad_or_trim_waveform(waveform, target_samples)
        if target_samples
        else np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
    )
    if len(wav) < win_length:
        wav = np.pad(wav, (0, win_length - len(wav)))
    wav = np.ascontiguousarray(wav, dtype=np.float32)

    # 分帧加 Hann 窗后做向量化 rFFT
    n_frames = 1 + (len(wav) - win_length) // hop_length
    stride = wav.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(n_frames, win_length),
        strides=(hop_length * stride, stride),
    ).copy()
    window = np.hanning(win_length).astype(np.float32)
    frames *= window[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)

    mel_fb = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel_spec = np.matmul(power, mel_fb.T).T  # (n_mels, T)
    log_mel = np.log(np.maximum(mel_spec, 1e-6)).astype(np.float32)

    # 片段级均值方差归一化（CMVN），增强跨车厢音量与麦克风增益鲁棒性
    mean = float(log_mel.mean())
    std = float(log_mel.std())
    return (log_mel - mean) / max(std, 1e-5)


def spec_augment(
    spec: torch.Tensor,
    *,
    num_freq_masks: int = 2,
    freq_mask_param: int = 8,
    num_time_masks: int = 2,
    time_mask_param: int = 16,
    noise_std: float = 0.05,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """仅用于训练集的 SpecAugment（频率遮蔽 + 时间遮蔽 + 轻微高斯扰动）。

    输入形状支持 (1, F, T) 或 (F, T)。
    """
    out = spec.clone()
    has_channel = out.ndim == 3
    f_dim = out.shape[-2]
    t_dim = out.shape[-1]

    if noise_std > 0:
        noise = torch.randn(out.shape, generator=generator, dtype=out.dtype, device=out.device)
        out = out + noise * noise_std

    for _ in range(num_freq_masks):
        width = int(torch.randint(0, min(freq_mask_param, f_dim) + 1, (1,), generator=generator).item())
        if width > 0:
            f0 = int(torch.randint(0, f_dim - width + 1, (1,), generator=generator).item())
            if has_channel:
                out[:, f0 : f0 + width, :] = 0.0
            else:
                out[f0 : f0 + width, :] = 0.0

    for _ in range(num_time_masks):
        width = int(torch.randint(0, min(time_mask_param, t_dim) + 1, (1,), generator=generator).item())
        if width > 0:
            t0 = int(torch.randint(0, t_dim - width + 1, (1,), generator=generator).item())
            if has_channel:
                out[:, :, t0 : t0 + width] = 0.0
            else:
                out[:, t0 : t0 + width] = 0.0

    return out
