import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from driver_voice_verify.config import Settings
from driver_voice_verify.schemas import SegmentMetadata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import generate_dataset as gen  # noqa: E402


@dataclass
class DummyProfile:
    value: int


@pytest.fixture
def generate_fixture(monkeypatch):
    def configure(hop_length=320, during_generation=lambda: None):
        records = [
            ("train", "nav_tts"),
            ("val", "nav_tts"),
            ("cal", "nav_tts"),
            ("test", "driver"),
            ("test", "passenger"),
            ("test", "nav_tts"),
        ]
        rows = [
            SegmentMetadata(
                segment_id=f"fixture-{i}",
                recording_id=f"r{i}",
                speaker_id=f"fixture{i}",
                speaker_role=role,
                is_natural_speech=int(role != "nav_tts"),
                split=split,
                snr_db=20,
                seed=i,
            )
            for i, (split, role) in enumerate(records)
        ]
        profiles = {row.speaker_id: DummyProfile(i) for i, row in enumerate(rows)}

        def build(**_):
            during_generation()
            return rows, profiles

        def waveform(seg, *_, sample_rate=16000):
            return (
                np.random.default_rng(seg.seed).normal(0, 0.01, 3 * sample_rate).astype(np.float32)
            )

        def synth(*_, sample_rate=16000, duration_sec=3, **_kw):
            return np.zeros(round(sample_rate * duration_sec), dtype=np.float32)

        monkeypatch.setattr(
            gen, "get_settings", lambda: Settings(_env_file=None, hop_length=hop_length)
        )
        monkeypatch.setattr(gen, "build_grouped_5973_dataset", build)
        monkeypatch.setattr(gen, "restore_waveform", waveform)
        monkeypatch.setattr(gen, "synthesize_segment_waveform", synth)

    return configure


@pytest.mark.parametrize("hop_length", [160, 640])
def test_incompatible_feature_shape_fails_before_publication(
    tmp_path, generate_fixture, hop_length
):
    output = tmp_path / "synthetic"
    generate_fixture(hop_length=hop_length)
    with pytest.raises(ValueError, match="64x149"):
        gen.generate_dataset(output)
    assert not output.exists()
    assert not list(tmp_path.glob(".synth_staging_*"))


def test_default_feature_shape_can_be_loaded(tmp_path, generate_fixture):
    from driver_voice_verify.data.corpus import load_dataset

    output = tmp_path / "synthetic"
    generate_fixture()
    summary = gen.generate_dataset(output)
    assert summary["feature_shape"] == [6, 64, 149]
    rows, features = load_dataset(output)
    try:
        assert len(rows) == 6 and features.shape == (6, 64, 149)
        assert np.isfinite(features[0, 0, 0])
    finally:
        features._mmap.close()
