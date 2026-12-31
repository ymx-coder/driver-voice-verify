"""核对计时请求的模板选择、样本分母以及注册录音隔离。"""

from types import SimpleNamespace

import numpy as np

from driver_voice_verify.evaluation import recordings


def test_benchmark_selects_matching_driver_and_records_early_exit():
    def verify_segment_file(**kwargs):
        compared = kwargs["audio_path"] != "nav"
        return SimpleNamespace(
            decision="MANUAL_REVIEW" if compared else "FILTERED_NON_TARGET",
            cosine_similarity=0.5 if compared else None,
        )

    items = [
        dict(segment_id=s, speaker_id=s, path=s, speaker_role=role)
        for s, role in [("a", "driver"), ("b", "driver"), ("nav", "nav_tts")]
    ]
    result = recordings.benchmark_3s_cpu_latency(
        SimpleNamespace(verify_segment_file=verify_segment_file), items, skip_cli=True
    )["pyav_comparisons"]
    assert [t["template_id"] for t in result["trials"]] == ["a", "b", "a"]
    assert result["completed"] == 2
    assert [t["compared"] for t in result["trials"]] == [True, True, False]


def test_trip_and_benchmark_source_recordings_excluded(monkeypatch, tmp_path):
    segments = [
        SimpleNamespace(segment_id=key, recording_id=rec, speaker_id="a", split="test")
        for key, rec in [("bench", "A"), ("trip", "B"), ("other_slice", "B"), ("free", "C")]
    ]
    manifest = {
        "benchmark_3s_wavs": [{"segment_id": "bench", "speaker_role": "driver", "speaker_id": "a"}],
        "mixed_vad_eval_trips": [
            {"target_driver_id": "a", "ground_truth_intervals": [{"segment_id": "trip"}]}
        ],
    }
    pipeline = SimpleNamespace(
        campp=SimpleNamespace(encoder_id="unit"),
        settings=SimpleNamespace(data_dir=tmp_path),
        store=SimpleNamespace(enroll_driver=lambda *args, **kwargs: None),
    )
    monkeypatch.setattr(recordings, "extract_embeddings", lambda *a, **kw: np.ones((1, 192)))
    assert recordings.enroll_test_drivers(pipeline, manifest, segments, np.array([])) == {
        "a": ["free"]
    }
