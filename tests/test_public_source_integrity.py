"""混音后片段的文件指纹不能替代原始声源隔离检查。"""

import json
import sys
from pathlib import Path

import pytest

from driver_voice_verify.data.labeled import FileSegment
from driver_voice_verify.data.splitter import verify_no_leakage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from verify_public_sources import check_manifest  # noqa: E402


def row(tag: str, split: str, source: str | None) -> FileSegment:
    return FileSegment(
        segment_id=tag,
        split=split,
        recording_id=f"recording-{tag}",
        speaker_id=f"speaker-{tag}",
        speaker_role="driver",
        is_natural_speech=1,
        path=f"{tag}.wav",
        sha256=tag * 64,
        source_sha256=source,
    )


def test_augmented_copies_cannot_cross_split() -> None:
    rows = [row("a", "train", "c" * 64), row("b", "test", "c" * 64)]
    with pytest.raises(ValueError, match="源录音跨集"):
        verify_no_leakage(rows)
    rows[1].split = "train"
    assert verify_no_leakage(rows)["source_hashes_verified"] == 1


def test_incomplete_source_coverage_cannot_report_zero_leakage() -> None:
    rows = [row("a", "train", None), row("b", "test", None)]
    assert verify_no_leakage(rows)["source_cross_split_count"] is None
    rows[0].source_sha256 = "d" * 64
    with pytest.raises(ValueError, match="仅部分片段"):
        verify_no_leakage(rows)


def test_event_lineage_requires_identical_trip_audio(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    rows = {"a": row("a", "test", "c" * 64)}
    for folder in (old, new):
        folder.mkdir()
        (folder / "trip.wav").write_bytes(b"same")
        event = {"speaker_id": "speaker-a", "speaker_role": "driver"}
        if folder == new:
            event["segment_id"] = "a"
        trip = {"trip_id": "t", "path": "trip.wav", "ground_truth_intervals": [event]}
        (folder / "sample_wavs_manifest.json").write_text(
            json.dumps({"mixed_vad_eval_trips": [trip], "benchmark_3s_wavs": []}),
            encoding="utf-8",
        )
    manifest, count = check_manifest(old, new, rows)
    assert count == 1
    assert manifest["mixed_vad_eval_trips"][0]["ground_truth_intervals"][0]["segment_id"] == "a"
    (old / "trip.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="重放音频不一致"):
        check_manifest(old, new, rows)
