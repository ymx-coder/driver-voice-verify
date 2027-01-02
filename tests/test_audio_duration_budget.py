"""Ordinary synthetic PCM durations obey the existing decode budget."""

import wave
from pathlib import Path

import numpy as np
import pytest

from driver_voice_verify.audio.ffmpeg_decoder import decode_audio_with_ffmpeg
from driver_voice_verify.exceptions import AudioValidationError


@pytest.mark.parametrize("samples", [320, 960])
def test_decode_preserves_short_pcm_within_budget(tmp_path: Path, samples: int):
    path = tmp_path / "short.wav"
    pcm = np.arange(samples, dtype=np.int16)
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(pcm.astype("<i2").tobytes())
    decoded = decode_audio_with_ffmpeg(
        path, backend="pyav", allow_fallback=False, max_duration_seconds=0.02
    )
    np.testing.assert_array_equal(decoded, pcm.astype(np.float32) / 32768.0)


def test_decode_rejects_ordinary_pcm_beyond_budget(tmp_path: Path):
    path = tmp_path / "longer.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(np.zeros(1600, dtype="<i2").tobytes())
    with pytest.raises(AudioValidationError):
        decode_audio_with_ffmpeg(
            path, backend="pyav", allow_fallback=False, max_duration_seconds=0.02
        )
