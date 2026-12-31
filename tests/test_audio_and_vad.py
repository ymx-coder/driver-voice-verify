"""Stage 4 测试：真实 FFmpeg 解码、安全边界校验、Log-Mel 特征、SpecAugment 与 VAD 适配层。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from driver_voice_verify.adapters.vad import OfflineAcousticVAD
from driver_voice_verify.audio import (
    build_speaker_profile,
    decode_audio_with_ffmpeg,
    extract_log_mel,
    spec_augment,
    synthesize_segment_waveform,
    write_wav_pcm16,
)
from driver_voice_verify.exceptions import AudioValidationError


def test_ffmpeg_real_decode_and_logmel_and_spec_augment(tmp_path: Path) -> None:
    profile = build_speaker_profile("DRV-TEST", "driver", seed=101)
    wav = synthesize_segment_waveform(profile, segment_seed=202, duration_sec=3.0)
    wav_path = tmp_path / "sample_3s.wav"
    write_wav_pcm16(wav_path, wav, sample_rate=16000)

    decoded = decode_audio_with_ffmpeg(wav_path, sample_rate=16000, backend="pyav")
    assert decoded.dtype == np.float32
    assert abs(len(decoded) - 48000) <= 64

    decoded_cli = decode_audio_with_ffmpeg(wav_path, sample_rate=16000, backend="ffmpeg_cli")
    assert abs(len(decoded_cli) - 48000) <= 64

    mel = extract_log_mel(decoded, sample_rate=16000, n_mels=64, hop_length=320)
    assert mel.shape[0] == 64
    assert mel.shape[1] >= 145
    assert np.isfinite(mel).all()

    aug = spec_augment(torch.from_numpy(mel).unsqueeze(0), generator=torch.Generator().manual_seed(7))
    assert aug.shape == (1, mel.shape[0], mel.shape[1])
    assert not torch.equal(aug, torch.from_numpy(mel).unsqueeze(0))


def test_ffmpeg_rejects_disallowed_extension_and_oversized_file(tmp_path: Path) -> None:
    bad = tmp_path / "malware.exe"
    bad.write_bytes(b"MZ1234")
    with pytest.raises(AudioValidationError):
        decode_audio_with_ffmpeg(bad)

    big = tmp_path / "too_big.wav"
    big.write_bytes(b"\x00" * (2 * 1024 * 1024))
    with pytest.raises(AudioValidationError):
        decode_audio_with_ffmpeg(big, max_file_mb=1.0)


def test_offline_vad_detects_both_nav_and_natural_speech() -> None:
    nav = build_speaker_profile("NAV-T", "nav_tts", seed=303)
    drv = build_speaker_profile("DRV-T", "driver", seed=404)
    silence = np.zeros(int(0.8 * 16000), dtype=np.float32)
    mixed = np.concatenate(
        [
            synthesize_segment_waveform(nav, segment_seed=1, duration_sec=2.4),
            silence,
            synthesize_segment_waveform(drv, segment_seed=2, duration_sec=2.4),
        ]
    )
    vad = OfflineAcousticVAD()
    intervals = vad.detect_speech(mixed, sample_rate=16000)
    assert len(intervals) >= 2
    assert intervals[0].end_sec < intervals[-1].end_sec
