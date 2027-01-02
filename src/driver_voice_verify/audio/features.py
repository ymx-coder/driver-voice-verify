"""Log-Mel 频谱特征提取与仅用于训练集的 SpecAugment 频谱增强。"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch

from driver_voice_verify.exceptions import AudioValidationError

# 波形契约：单声道浮点 PCM，幅度归一化到 [-1, 1]（允许极小浮点过冲）。
MAX_WAVEFORM_AMPLITUDE = 1.001


def validate_waveform_array(
    waveform: object,
    *,
    sample_rate: int | None = None,
    expected_sample_rate: int | None = 16000,
    allow_empty: bool = False,
) -> np.ndarray:
    """校验波形契约并返回 float32 一维数组，契约外输入明确报错而非静默算错。

    拒绝：非 16 kHz 采样率、复数/布尔/对象/字符串 dtype、整型 dtype
    （int16 量纲须先归一化）、多维数组、NaN/Inf、幅度超出 [-1, 1]。
    """
    if sample_rate is not None:
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
            raise AudioValidationError(f"sample_rate 必须为整数，收到 {sample_rate!r}。")
        if expected_sample_rate is not None and int(sample_rate) != expected_sample_rate:
            raise AudioValidationError(
                f"波形采样率必须为 {expected_sample_rate} Hz，收到 {int(sample_rate)} Hz；"
                "请先重采样到 16 kHz 再调用。"
            )
        if int(sample_rate) <= 0:
            raise AudioValidationError("sample_rate 必须为正整数。")
    raw = np.asarray(waveform)
    if raw.dtype.kind == "c":
        raise AudioValidationError("音频波形不能为复数 dtype，请传入实数单声道 PCM。")
    if raw.dtype.kind not in "f":
        raise AudioValidationError(
            f"音频波形必须为浮点 dtype 且幅度归一化到 [-1, 1]，收到 dtype={raw.dtype}；"
            "int16 等整型 PCM 须先除以满量程归一化。"
        )
    if raw.ndim != 1:
        raise AudioValidationError(
            f"音频波形必须为一维单声道数组，收到 {raw.ndim} 维数组 (shape={raw.shape})。"
        )
    arr = np.ascontiguousarray(raw, dtype=np.float32)
    if len(arr) == 0:
        if allow_empty:
            return arr
        raise AudioValidationError("音频波形为空。")
    if not np.isfinite(arr).all():
        raise AudioValidationError("音频波形包含 NaN/Inf 非有限值。")
    peak = float(np.max(np.abs(arr)))
    if peak > MAX_WAVEFORM_AMPLITUDE:
        raise AudioValidationError(
            f"音频波形幅度超出 [-1, 1] 契约（峰值 {peak:.4g}），"
            "疑似未归一化的整型量纲或增益溢出，请先归一化。"
        )
    return arr


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


@lru_cache(maxsize=8, typed=True)
def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 64,
    fmin: float = 50.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    """构建标准三角形 Mel 滤波器组矩阵，形状为 (n_mels, n_fft // 2 + 1)。"""
    for _name, _value in (("sample_rate", sample_rate), ("n_fft", n_fft), ("n_mels", n_mels)):
        if isinstance(_value, bool) or not isinstance(_value, (int, np.integer)) or _value <= 0:
            raise ValueError(f"{_name} 必须为正整数，收到 {_value!r}。")
    if not (math.isfinite(fmin) and math.isfinite(fmax)):
        raise ValueError(f"fmin/fmax 必须为有限值，收到 fmin={fmin!r}, fmax={fmax!r}。")
    upper_hz = min(float(fmax), sample_rate / 2.0)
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
    # 缓存数组被所有调用方共享：返回只读视图，禁止原地修改污染全局
    fbank.setflags(write=False)
    return fbank


@lru_cache(maxsize=8, typed=True)
def _hann_window(win_length: int) -> np.ndarray:
    win = np.hanning(win_length).astype(np.float32)
    win.setflags(write=False)
    return win


def _pad_or_trim_checked(wav: np.ndarray, target_samples: int) -> np.ndarray:
    if len(wav) == 0:
        return np.zeros(int(target_samples), dtype=np.float32)
    if len(wav) == target_samples:
        return wav
    if len(wav) > target_samples:
        start = (len(wav) - target_samples) // 2
        return np.ascontiguousarray(wav[start : start + target_samples], dtype=np.float32)
    return np.resize(wav, int(target_samples)).astype(np.float32)


def pad_or_trim_waveform(waveform: np.ndarray, target_samples: int = 48000) -> np.ndarray:
    """将变长 VAD 语音片段对齐至固定窗口（采用循环平铺填充，避免尾部补零导致 CMVN 分布偏移）。"""
    if isinstance(target_samples, bool) or not isinstance(target_samples, (int, np.integer)):
        raise ValueError(f"target_samples 必须为正整数，收到 {target_samples!r}。")
    if target_samples <= 0:
        raise ValueError("target_samples 必须为正整数。")
    wav = validate_waveform_array(waveform, allow_empty=True)
    out = _pad_or_trim_checked(wav, int(target_samples))
    return out.copy() if out is wav else out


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
    for _name, _value in (
        ("sample_rate", sample_rate),
        ("n_fft", n_fft),
        ("win_length", win_length),
        ("hop_length", hop_length),
        ("n_mels", n_mels),
    ):
        if isinstance(_value, bool) or not isinstance(_value, (int, np.integer)) or _value <= 0:
            raise ValueError(f"{_name} 必须为正整数，收到 {_value!r}。")
    if n_fft > 16384 or win_length > 16384 or hop_length < 40 or n_mels > 256:
        raise ValueError(
            "声学参数超出安全上限（n_fft/win_length<=16384、hop_length>=40、n_mels<=256），"
            f"收到 n_fft={n_fft}, win_length={win_length}, hop_length={hop_length}, n_mels={n_mels}。"
        )
    if win_length <= 0 or hop_length <= 0 or n_fft < win_length:
        raise ValueError(
            f"分帧参数须满足 n_fft >= win_length > 0 且 hop_length > 0，"
            f"收到 n_fft={n_fft}, win_length={win_length}, hop_length={hop_length}。"
        )
    if target_samples is not None and (
        isinstance(target_samples, bool)
        or not isinstance(target_samples, (int, np.integer))
        or target_samples <= 0
    ):
        raise ValueError("target_samples 必须为正整数或 None。")
    checked = validate_waveform_array(waveform)
    wav = _pad_or_trim_checked(checked, int(target_samples)) if target_samples else checked
    if len(wav) < win_length:
        wav = np.pad(wav, (0, win_length - len(wav)))
    wav = np.ascontiguousarray(wav, dtype=np.float32)

    # 分帧加 Hann 窗后做向量化 rFFT
    n_frames = 1 + (len(wav) - win_length) // hop_length
    if n_frames > 20000 or n_frames * win_length > 40_000_000:
        raise ValueError("Log-Mel 帧矩阵超出安全上限，请检查 hop_length/win_length 与片段时长。")
    stride = wav.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(n_frames, win_length),
        strides=(hop_length * stride, stride),
    ).copy()
    frames *= _hann_window(win_length)[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    power = (spec.real.astype(np.float64) ** 2 + spec.imag.astype(np.float64) ** 2).astype(
        np.float32
    )

    mel_fb = build_mel_filterbank(sample_rate=sample_rate, n_fft=n_fft, n_mels=n_mels)
    mel_spec = np.matmul(power, mel_fb.T).T  # (n_mels, T)
    log_mel = np.log(np.maximum(mel_spec, 1e-6)).astype(np.float32)
    if not np.isfinite(log_mel).all():
        raise AudioValidationError("Log-Mel 特征包含非有限值，输入波形异常。")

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

    输入形状支持 (1, F, T) 或 (F, T) 的实数浮点张量，输出须为有限值。
    参数非法时明确报错，不静默跳过增强。
    """
    for _name, _value in (
        ("num_freq_masks", num_freq_masks),
        ("freq_mask_param", freq_mask_param),
        ("num_time_masks", num_time_masks),
        ("time_mask_param", time_mask_param),
    ):
        if isinstance(_value, bool) or not isinstance(_value, (int, np.integer)) or _value < 0:
            raise ValueError(f"{_name} 必须为非负整数，收到 {_value!r}。")
    if isinstance(noise_std, bool) or not isinstance(noise_std, (int, float, np.floating)):
        raise ValueError(f"noise_std 必须为非负有限值，收到 {noise_std!r}。")
    if not math.isfinite(float(noise_std)) or float(noise_std) < 0.0:
        raise ValueError(f"noise_std 必须为非负有限值，收到 {noise_std!r}。")
    if (
        not isinstance(spec, torch.Tensor)
        or spec.ndim not in (2, 3)
        or (spec.ndim == 3 and spec.shape[0] != 1)
    ):
        raise ValueError("spec 必须为形状 (F, T) 或 (1, F, T) 的 Tensor。")
    if not spec.is_floating_point():
        raise ValueError("spec 必须为实数浮点 Tensor。")
    if spec.numel() == 0 or not torch.isfinite(spec).all():
        raise ValueError("spec 不能为空且须全部为有限值。")
    out = spec.clone()
    has_channel = out.ndim == 3
    f_dim = out.shape[-2]
    t_dim = out.shape[-1]

    if noise_std > 0:
        noise = torch.randn(out.shape, generator=generator, dtype=out.dtype, device=out.device)
        out = out + noise * float(noise_std)

    for _ in range(int(num_freq_masks)):
        width = int(
            torch.randint(0, min(int(freq_mask_param), f_dim) + 1, (1,), generator=generator).item()
        )
        if width > 0:
            f0 = int(torch.randint(0, f_dim - width + 1, (1,), generator=generator).item())
            if has_channel:
                out[:, f0 : f0 + width, :] = 0.0
            else:
                out[f0 : f0 + width, :] = 0.0

    for _ in range(int(num_time_masks)):
        width = int(
            torch.randint(0, min(int(time_mask_param), t_dim) + 1, (1,), generator=generator).item()
        )
        if width > 0:
            t0 = int(torch.randint(0, t_dim - width + 1, (1,), generator=generator).item())
            if has_channel:
                out[:, :, t0 : t0 + width] = 0.0
            else:
                out[:, t0 : t0 + width] = 0.0

    if not torch.isfinite(out).all():
        raise ValueError("增强后的 spec 必须全部为有限值。")
    return out
