"""Cover PCM equivalence, cache binding and transaction boundaries without a running stack."""

import io
import os
import wave

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from driver_voice_verify.audio.ffmpeg_decoder import _canonical_pcm16, _decode_with_pyav_source
from driver_voice_verify.jobs.cache import SealedCache
from driver_voice_verify.jobs.store import Jobs


def pcm(samples):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(samples.astype("<i2").tobytes())
    return stream.getvalue()


def test_pcm_exactly_matches_decoder():
    blob = pcm(np.arange(-32768, 32768, dtype=np.int32))
    expected = _decode_with_pyav_source(io.BytesIO(blob), sample_rate=16000, max_duration_seconds=5)
    np.testing.assert_array_equal(_canonical_pcm16(blob, 16000, 5), expected)
    for other in (
        blob[:-2],
        blob + b"extra",
        blob[:20] + b"\x03" + blob[21:],
        blob[:22] + b"\x02" + blob[23:],
    ):
        assert _canonical_pcm16(other, 16000, 5) is None
    assert _canonical_pcm16(blob, 16000, 1) is None
    assert _canonical_pcm16(blob, 8000, 5) is None


def test_result_cannot_be_reused_for_another_task(monkeypatch):
    monkeypatch.setenv("JOB_DATA_KEY", os.urandom(32).hex())
    cache = SealedCache()
    data = cache.seal("result:first", b"ok")
    assert cache.open("result:first", data) == b"ok"
    with pytest.raises(InvalidTag):
        cache.open("result:other", data)


@pytest.mark.parametrize(
    ("attempt", "reason", "status", "delay"),
    [
        (1, "ConnectionError", "retry", 1),
        (2, "worker_lost", "retry", 2),
        (3, "ConnectionError", "failed", 0),
        (1, "StaleTemplate", "failed", 0),
        (1, "AudioValidationError", "failed", 0),
        (1, None, "done", None),
    ],
)
def test_terminal_and_retry_events(attempt, reason, status, delay):
    calls = []

    class Cursor:
        def execute(self, sql, args):
            calls.append((sql, args))

    Jobs.__new__(Jobs).finish(Cursor(), "test", attempt, None if reason else b"done", reason)
    assert calls[-1][1][0] == status
    if delay is None:
        assert len(calls) == 1
    else:
        assert len(calls) == 2
        assert calls[0][1] == ("test", attempt + int(status == "retry"), status == "failed", delay)
