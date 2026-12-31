"""为离线片段实验合成可重复的声学波形。

同一档案共享基础音色，片段级随机数控制频带漂移和路噪。两类音频都可能带
提示音，减少模型仅凭提示音区分类别的机会。合成器不产生可理解的连续语句，
因此语音检测与全流程计时另用系统语音引擎生成的读音验证。
"""

from __future__ import annotations

import math
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VALID_SPEAKER_ROLES: frozenset[str] = frozenset({"driver", "passenger", "nav_tts"})


def _validate_role(role: object) -> str:
    if role not in VALID_SPEAKER_ROLES:
        raise ValueError(
            f"role 必须为 {sorted(VALID_SPEAKER_ROLES)} 之一，收到 {role!r}；"
            "拼写错误不会再静默走自然语音分支。"
        )
    return str(role)


@dataclass(frozen=True)
class SpeakerAcousticProfile:
    """说话人声道物理参数。"""

    speaker_id: str
    role: str  # driver | passenger | nav_tts
    f0_hz: float
    formants_hz: tuple[float, float, float, float]
    bandwidths_hz: tuple[float, float, float, float]
    spectral_tilt: float
    syllable_rate_hz: float
    pitch_variation: float


def build_speaker_profile(speaker_id: str, role: str, seed: int) -> SpeakerAcousticProfile:
    """基于固定种子为每位说话人或导航音色生成可复现的声道参数。"""
    _validate_role(role)
    rng = np.random.default_rng(seed)
    if role == "nav_tts":
        f0 = float(rng.uniform(135.0, 230.0))
        f1 = float(rng.uniform(380.0, 780.0))
        f2 = float(rng.uniform(1150.0, 2250.0))
        f3 = float(rng.uniform(2450.0, 3350.0))
        f4 = float(rng.uniform(3350.0, 4150.0))
        bws = (80.0, 120.0, 160.0, 200.0)
        tilt = float(rng.uniform(0.82, 1.22))
        syl_rate = float(rng.uniform(3.8, 5.2))
        pitch_var = float(rng.uniform(0.022, 0.055))
    else:
        is_female = bool(rng.random() < 0.35 if role == "driver" else rng.random() < 0.5)
        f0 = float(rng.uniform(170.0, 250.0) if is_female else rng.uniform(92.0, 168.0))
        f1 = float(rng.uniform(320.0, 820.0))
        f2 = float(rng.uniform(980.0, 2450.0))
        f3 = float(rng.uniform(2380.0, 3550.0))
        f4 = float(rng.uniform(3420.0, 4550.0))
        bws = (
            float(rng.uniform(68.0, 118.0)),
            float(rng.uniform(98.0, 158.0)),
            float(rng.uniform(138.0, 218.0)),
            float(rng.uniform(180.0, 260.0)),
        )
        tilt = float(rng.uniform(0.92, 1.48))
        syl_rate = float(rng.uniform(2.9, 5.6))
        pitch_var = float(rng.uniform(0.048, 0.128))

    return SpeakerAcousticProfile(
        speaker_id=speaker_id,
        role=role,
        f0_hz=f0,
        formants_hz=(f1, f2, f3, f4),
        bandwidths_hz=bws,
        spectral_tilt=tilt,
        syllable_rate_hz=syl_rate,
        pitch_variation=pitch_var,
    )


def synthesize_segment_waveform(
    profile: SpeakerAcousticProfile,
    *,
    segment_seed: int,
    sample_rate: int = 16000,
    duration_sec: float = 3.0,
    snr_db: float = 12.0,
    hard_case: bool = False,
) -> np.ndarray:
    """合成带车厢路噪、信道重叠与难例混淆的单条 16kHz 语音/导航播报波形。"""
    _validate_role(profile.role)
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise ValueError("sample_rate 必须为正整数。")
    if sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数。")
    if not np.isfinite(duration_sec) or duration_sec <= 0.0:
        raise ValueError("duration_sec 必须为正有限值。")
    if isinstance(snr_db, bool) or not isinstance(snr_db, (int, float, np.floating)):
        raise ValueError(f"snr_db 必须为有限值，收到 {snr_db!r}。")
    if not math.isfinite(float(snr_db)):
        raise ValueError(f"snr_db 必须为有限值，收到 {snr_db!r}；NaN 不会再被吞成下限值。")
    profile_numbers = (
        profile.f0_hz,
        profile.spectral_tilt,
        profile.syllable_rate_hz,
        profile.pitch_variation,
        *profile.formants_hz,
        *profile.bandwidths_hz,
    )
    if not all(math.isfinite(float(v)) for v in profile_numbers):
        raise ValueError("说话人档案数值参数必须全部为有限值。")
    if profile.f0_hz <= 0 or profile.syllable_rate_hz <= 0:
        raise ValueError("说话人档案 f0_hz 与 syllable_rate_hz 必须为正值。")
    n_samples = int(round(sample_rate * duration_sec))
    if n_samples < 1:
        raise ValueError("采样点数 n_samples 必须至少为 1。")
    rng = np.random.default_rng(segment_seed)
    t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)

    # 1. 基频与语调轮廓（跨语段波动更贴近真实情绪与语境）
    utterance_f0 = profile.f0_hz * float(rng.uniform(0.925, 1.075))
    pitch_depth = profile.pitch_variation * float(rng.uniform(0.75, 1.25))
    if hard_case:
        # 难例混淆：自然对话平调低语 vs 拟人化带起伏导航播报
        pitch_depth = pitch_depth * (0.45 if profile.role != "nav_tts" else 1.85)

    mod_freq = float(rng.uniform(0.6, 2.3))
    phase_mod = float(rng.uniform(0.0, 2.0 * np.pi))
    inst_f0 = utterance_f0 * (1.0 + pitch_depth * np.sin(2.0 * np.pi * mod_freq * t + phase_mod))
    phase = 2.0 * np.pi * np.cumsum(inst_f0, dtype=np.float64) / float(sample_rate)

    # 2. 声门脉冲谐波源（附加随机麦克风距离引起的频谱倾斜扰动）
    eff_tilt = max(0.55, profile.spectral_tilt + float(rng.uniform(-0.18, 0.18)))
    source = np.zeros(n_samples, dtype=np.float32)
    for k in range(1, 14):
        amp = float(1.0 / (k**eff_tilt))
        source += amp * np.sin(k * phase).astype(np.float32)

    # 3. 音节包络（难例中导航与自然对话互相借用节奏，避免靠包络轻易满分）
    use_regular_cadence = (profile.role == "nav_tts" and not hard_case) or (
        profile.role != "nav_tts" and hard_case and rng.random() < 0.45
    )
    if use_regular_cadence:
        cadence = profile.syllable_rate_hz * float(rng.uniform(0.88, 1.12))
        jitter = rng.uniform(0.75, 1.15, size=12).astype(np.float32)
        mod_env = np.interp(
            np.linspace(0.0, 11.0, n_samples, dtype=np.float32),
            np.arange(12, dtype=np.float32),
            jitter,
        )
        envelope = (
            (
                0.48
                + 0.52
                * np.maximum(0.0, np.sin(2.0 * np.pi * cadence * t + float(rng.uniform(0, 3.14))))
            )
            * mod_env
        ).astype(np.float32)
    else:
        n_knots = int(rng.integers(10, 18))
        knot_vals = rng.uniform(0.10, 1.0, size=n_knots).astype(np.float32)
        pause_idx = int(rng.integers(2, n_knots - 2))
        knot_vals[pause_idx] = float(rng.uniform(0.03, 0.16))
        envelope = np.interp(
            np.linspace(0.0, n_knots - 1, n_samples, dtype=np.float32),
            np.arange(n_knots, dtype=np.float32),
            knot_vals,
        ).astype(np.float32)

    raw_voice = source * envelope

    # 4. 频域共振峰塑形 + 存在真实重叠的扬声器/麦克风频响
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate).astype(np.float32)
    spec = np.fft.rfft(raw_voice)

    transfer = np.full_like(freqs, 0.08, dtype=np.float32)
    gains = (1.35, 1.05, 0.72, 0.45)
    for f_center, bw, gain in zip(profile.formants_hz, profile.bandwidths_hz, gains, strict=True):
        fc = f_center * float(rng.uniform(0.935, 1.065))
        half_bw = max(bw * float(rng.uniform(0.85, 1.15)) * 0.5, 25.0)
        transfer += gain / (1.0 + ((freqs - fc) / half_bw) ** 2)

    if profile.role == "nav_tts":
        low_cut = float(rng.uniform(200.0, 310.0) if hard_case else rng.uniform(260.0, 360.0))
        high_cut = float(rng.uniform(3700.0, 4800.0) if hard_case else rng.uniform(3300.0, 4100.0))
        band = (1.0 / (1.0 + (low_cut / np.maximum(freqs, 1.0)) ** 3)) * (
            1.0 / (1.0 + (freqs / high_cut) ** 5)
        )
        res_gain = float(rng.uniform(0.05, 0.16) if hard_case else rng.uniform(0.18, 0.34))
        box_res = 1.0 + res_gain * np.exp(
            -0.5 * ((freqs - float(rng.uniform(1200, 1650))) / 280.0) ** 2
        )
        transfer *= (band * box_res).astype(np.float32)
    else:
        # 难例模拟蓝牙免提/低端车机麦克风窄带，与导航扬声器频响发生重叠
        low_cut = float(rng.uniform(220.0, 320.0) if hard_case else rng.uniform(95.0, 185.0))
        high_cut = float(rng.uniform(3400.0, 4300.0) if hard_case else rng.uniform(4800.0, 6600.0))
        mic_band = (1.0 / (1.0 + (low_cut / np.maximum(freqs, 1.0)) ** 2.5)) * (
            1.0 / (1.0 + (freqs / high_cut) ** 4)
        )
        transfer *= mic_band.astype(np.float32)

    shaped = np.fft.irfft(spec * transfer, n=n_samples).astype(np.float32)

    # 仅少量片段偶发极轻微系统提示音（导航 14%、自然对话 10% 均有概率出现，防止特征捷径）
    chime_prob = 0.14 if profile.role == "nav_tts" else 0.10
    if rng.random() < chime_prob:
        chime_len = int(0.14 * sample_rate)
        tc = t[:chime_len]
        offset = int(rng.integers(0, max(1, n_samples - chime_len)))
        chime = (
            0.16
            * np.exp(-tc * 13.0)
            * (np.sin(2.0 * np.pi * 880.0 * tc) + 0.5 * np.sin(2.0 * np.pi * 1320.0 * tc))
        ).astype(np.float32)
        shaped[offset : offset + chime_len] += chime * float(np.std(shaped) + 1e-4)

    # 5. 加入真实宽范围网约车座舱噪声（引擎轰鸣 + 胎噪 + 风噪）
    white = rng.normal(0.0, 1.0, size=n_samples).astype(np.float32)
    noise_spec = np.fft.rfft(white)
    pink_weight = 1.0 / np.sqrt(np.maximum(freqs, 40.0))
    rumble_scale = float(rng.uniform(0.9, 2.0))
    rumble = rumble_scale * np.exp(-0.5 * ((freqs - 115.0) / 50.0) ** 2)
    pink_weight = pink_weight * (1.0 + rumble)
    cabin_noise = np.fft.irfft(noise_spec * pink_weight, n=n_samples).astype(np.float32)

    sig_power = float(np.mean(shaped**2)) + 1e-9
    noise_power = float(np.mean(cabin_noise**2)) + 1e-9
    effective_snr = max(3.5, snr_db - (5.0 if hard_case else 2.0))
    target_noise_power = sig_power / (10.0 ** (effective_snr / 10.0))
    cabin_noise *= float(np.sqrt(target_noise_power / noise_power))

    mixed = shaped + cabin_noise
    peak = float(np.max(np.abs(mixed))) + 1e-6
    gain_scale = float(rng.uniform(0.50, 0.90))
    return (mixed / peak * gain_scale).astype(np.float32)


def write_wav_pcm16(path: Path, waveform: np.ndarray, sample_rate: int = 16000) -> None:
    """将一维单声道 float32 [-1, 1] 波形写入标准 16-bit 单声道 WAV 文件。"""
    raw = np.asarray(waveform)
    if raw.dtype.kind not in "f":
        raise ValueError(
            f"write_wav_pcm16 仅接受浮点 [-1, 1] 波形，收到 dtype={raw.dtype}；"
            "整型 PCM 须先归一化。"
        )
    arr = raw.astype(np.float32)
    if arr.ndim != 1:
        raise ValueError(
            f"write_wav_pcm16 仅接受一维单声道波形，收到 {arr.ndim} 维数组 (shape={arr.shape})。"
        )
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise ValueError("sample_rate 必须为正整数。")
    if sample_rate <= 0:
        raise ValueError("sample_rate 必须为正整数。")
    if len(arr) == 0 or not np.isfinite(arr).all():
        raise ValueError("波形为空或包含 NaN 或 Inf 非有限值，无法写入 WAV。")
    if float(np.max(np.abs(arr))) > 1.001:
        raise ValueError("波形幅度超出 [-1, 1]，拒绝静默削波写入；请先归一化。")
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
