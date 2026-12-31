"""Regression coverage for ordinary evidence report publication failures."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify_public_sources as vps  # noqa: E402


@pytest.fixture
def evidence_inputs(tmp_path, monkeypatch):
    data, clips, replay, output = [tmp_path / name for name in ("data", "clips", "replay", "out")]
    for path in (data, clips, replay / "dataset", output):
        path.mkdir(parents=True)
    for folder in (data, replay / "dataset"):
        for name in ("segments.jsonl", "features.npy"):
            (folder / name).write_bytes(b"fixture")
    (clips / "clip.wav").write_bytes(b"opaque fixture")
    row = SimpleNamespace(
        segment_id="fixture",
        split="test",
        path="clip.wav",
        sha256=vps.fingerprint(clips / "clip.wav"),
        source_sha256="fixture",
        speaker_role="nav_tts",
        is_natural_speech=False,
        model_dump=lambda **_: {"fixture": True},
    )
    matrix = np.zeros((1, 64, 149), dtype=np.float16)
    monkeypatch.setattr(vps, "load_dataset", lambda _: ([row], matrix))
    monkeypatch.setattr(
        vps,
        "verify_no_leakage",
        lambda _: {
            "source_hashes_verified": 1,
            "split_counts": {"test": 1},
        },
    )
    monkeypatch.setattr(
        vps,
        "check_manifest",
        lambda *_: (
            {
                "benchmark_3s_wavs": [],
                "mixed_vad_eval_trips": [],
            },
            0,
        ),
    )
    monkeypatch.setattr(vps, "infer_nav_pool_sizes_from_segments", lambda _: {})
    return data, clips, replay, output


@pytest.mark.parametrize("name", ["source_hashes.tsv", "summary.json"])
def test_write_failure_cleans_staging_before_retry(evidence_inputs, monkeypatch, name):
    output = evidence_inputs[-1]
    open_file = Path.open

    def fail(path, *args, **kwargs):
        if path.name == name and args and args[0] == "x":
            raise OSError("fixture write error")
        return open_file(path, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(Path, "open", fail)
        with pytest.raises(OSError, match="fixture write error") as retained:
            vps.verify_replay(*evidence_inputs)
    # Keep the error and its traceback alive until after the retry.
    assert retained.value is not None
    assert not list(output.iterdir())
    vps.verify_replay(*evidence_inputs)
    assert {p.name for p in output.iterdir()} == {
        "source_hashes.tsv",
        "sample_wavs_manifest.json",
        "summary.json",
    }


def test_publish_interrupt_rolls_back_and_allows_retry(evidence_inputs, monkeypatch):
    output = evidence_inputs[-1]
    rename = Path.rename

    def interrupt(path, target):
        if Path(target) == output / "sample_wavs_manifest.json":
            raise KeyboardInterrupt("fixture interrupted publication")
        return rename(path, target)

    with monkeypatch.context() as context:
        context.setattr(Path, "rename", interrupt)
        with pytest.raises(KeyboardInterrupt, match="fixture interrupted publication"):
            vps.verify_replay(*evidence_inputs)
    assert not list(output.iterdir())
    vps.verify_replay(*evidence_inputs)
    assert len(list(output.iterdir())) == 3


def test_success_and_repeat_preserves_evidence(evidence_inputs):
    output = evidence_inputs[-1]
    vps.verify_replay(*evidence_inputs)
    previous = {p.name: p.read_bytes() for p in output.iterdir()}
    assert len(previous) == 3
    with pytest.raises(FileExistsError):
        vps.verify_replay(*evidence_inputs)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == previous
