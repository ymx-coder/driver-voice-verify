"""Measure the actual ONNX, filter and template paths on fixed, public clips."""

import json
import statistics
import time
import uuid
from collections import defaultdict
from pathlib import Path

from driver_voice_verify.config import get_settings
from driver_voice_verify.jobs.cache import SealedCache, TemplateSnapshot, revision
from driver_voice_verify.verification import DriverVoiceVerificationPipeline
from driver_voice_verify.verification import pipeline as core

times = defaultdict(list)


def measure(obj, name):
    fn = getattr(obj, name)

    def call(*a, **kw):
        start = time.perf_counter()
        result = fn(*a, **kw)
        times[name].append((time.perf_counter() - start) * 1000)
        return result

    setattr(obj, name, call)


def clip(n):
    return Path(f"/clips/SEG-{n:05}.wav").read_bytes()


def profile():
    measure(core, "decode_audio_bytes")
    driver = "profile" + uuid.uuid4().hex
    cache = SealedCache()
    clips = [clip(n) for n in range(4975, 4999)]

    for threads in (1, 2, 4, 6):
        pipe = DriverVoiceVerificationPipeline(
            settings=get_settings().model_copy(update={"campp_threads": threads})
        )
        store = pipe.store
        pipe.enroll_driver_from_bytes(driver, [("a.wav", clip(4974))])
        stamp = revision(store, driver)
        pipe.store = TemplateSnapshot(store, cache, driver, stamp)
        for obj, n in (
            (pipe.vad, "detect_speech"),
            (pipe.campp, "extract_waveform_with_meta"),
            (pipe, "_template"),
            (pipe, "_extract_mel"),
            (pipe, "predict_natural_speech_prob"),
            (pipe, "verify_recording_bytes"),
        ):
            measure(obj, n)
        try:
            times.clear()
            for audio in clips[:2] + clips:
                pipe.verify_recording_bytes(
                    driver_id=driver, raw_bytes=audio, create_review_ticket=False
                )
            print(
                json.dumps(
                    dict(
                        threads=threads,
                        first_template_ms=times["_template"][0],
                        medians={k: round(statistics.median(v[2:]), 3) for k, v in times.items()},
                    )
                ),
                flush=True,
            )
        finally:
            store.delete_driver(driver)


if __name__ == "__main__":
    profile()
