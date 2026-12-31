"""Evidence window timestamps describe the actual sample span."""
from types import SimpleNamespace

import numpy as np
import pytest

from driver_voice_verify.verification.pipeline import DriverVoiceVerificationPipeline


@pytest.mark.parametrize(
    ("size", "start", "claimed_end", "expected_start", "expected_end", "expected_size"),
    [
        (16000, 2.0, 5.0, 2.0, 3.0, 16000),
        (6400, 0.5, 0.6, 0.5, 0.9, 6400),
        (48000, 1.25, 4.25, 1.25, 4.25, 48000),
        (64000, 2.0, 6.0, 2.5, 5.5, 48000),
    ],
)
def test_window_timestamps_match_sample_span(
    size, start, claimed_end, expected_start, expected_end, expected_size
):
    fixture = SimpleNamespace(settings=SimpleNamespace(sample_rate=16000, segment_seconds=3.0))
    waveform = np.zeros(size, dtype=np.float32)
    window, actual_start, actual_end = DriverVoiceVerificationPipeline._evidence_window(
        fixture, waveform, start, claimed_end
    )
    assert len(window) == expected_size
    assert actual_start == pytest.approx(expected_start)
    assert actual_end == pytest.approx(expected_end)
    assert actual_end - actual_start == pytest.approx(len(window) / 16000)
