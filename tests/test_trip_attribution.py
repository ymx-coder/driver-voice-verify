"""对照时间标注归因，防止用乘客误匹配掩盖司机误拒。"""

from pathlib import Path
from types import SimpleNamespace

from driver_voice_verify.evaluation.recordings import eval_end_to_end_vad_trips


def _score(tmp_path: Path, labels: list[tuple[str, str | None]]) -> dict:
    path = tmp_path / "example.wav"
    path.write_bytes(b"fixture")
    events, windows = [], []
    for i, (role, decision) in enumerate(labels):
        interval = {"start_sec": i * 3, "end_sec": i * 3 + 2}
        events.append(dict(interval, is_natural_speech=1, speaker_role=role, speaker_id=role))
        if decision:
            compared = decision != "FILTERED_NON_TARGET"
            windows.append(
                SimpleNamespace(
                    **interval,
                    decision=decision,
                    passed_broadcast_filter=compared,
                    cosine_similarity=0.1 if compared else None,
                )
            )
    response = SimpleNamespace(
        segments=windows,
        overall_decision="ACCEPT_MATCH"
        if any(w.decision == "ACCEPT_MATCH" for w in windows)
        else "FILTERED_NON_TARGET",
    )
    pipeline = SimpleNamespace(
        verify_recording_bytes=lambda **_: response,
        thresholds_source="fixed",
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    trip = {"path": path, "target_driver_id": "driver", "ground_truth_intervals": events}
    return eval_end_to_end_vad_trips(pipeline, [trip])


def test_passenger_false_accept_cannot_count_as_driver_hit(tmp_path: Path) -> None:
    metrics = _score(
        tmp_path,
        [
            ("driver", "REJECT_MISMATCH"),
            ("driver", "MANUAL_REVIEW"),
            ("driver", "FILTERED_NON_TARGET"),
            ("driver", None),
            ("passenger", "ACCEPT_MATCH"),
            ("passenger", "FILTERED_NON_TARGET"),
        ],
    )
    assert metrics["any_match_trip_rate_pct"] == 100
    assert metrics["driver_hit_trip_rate_pct"] == 0
    assert metrics["counts"]["passenger_hit_without_driver_hit_trips"] == 1
    assert metrics["driver_compared_false_reject_rate_pct"] == 50
    assert metrics["passenger_event_false_accept_rate_pct"] == 50
    assert metrics["passenger_compared_false_accept_rate_pct"] == 100
    for key in ("rejected", "review", "filtered", "missed"):
        assert metrics["counts"]["driver_" + key] == 1


def test_no_comparison_has_no_conditional_rate(tmp_path: Path) -> None:
    metrics = _score(tmp_path, [("driver", None), ("passenger", None)])
    assert metrics["driver_compared_false_reject_rate_pct"] is None
    assert metrics["passenger_compared_false_accept_rate_pct"] is None
    assert metrics["passenger_event_false_accept_rate_pct"] == 0
