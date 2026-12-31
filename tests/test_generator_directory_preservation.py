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


@pytest.mark.parametrize("scenario", ["nested", "late"])
def test_unrelated_ordinary_file_survives_refusal(tmp_path, generate_fixture, scenario):
    output = tmp_path / "synthetic"
    output.mkdir()
    note = output / "note.txt"
    if scenario == "nested":
        note = output / "sample_wavs" / "note.txt"
        note.parent.mkdir()
        note.write_text("ordinary fixture note", encoding="utf-8")
        generate_fixture()
    else:
        generate_fixture(
            during_generation=lambda: note.write_text("ordinary fixture note", encoding="utf-8")
        )
    with pytest.raises(FileExistsError):
        gen.generate_dataset(output)
    assert note.read_text(encoding="utf-8") == "ordinary fixture note"
    assert not (output / "features_5973.npy").exists()
    assert not list(tmp_path.glob(".synth_staging_*"))


def test_normal_regeneration_and_force_contract(tmp_path, generate_fixture):
    output = tmp_path / "synthetic"
    generate_fixture()
    gen.generate_dataset(output)
    previous = sorted(p.name for p in (output / "sample_wavs").iterdir())
    gen.generate_dataset(output)
    assert sorted(p.name for p in (output / "sample_wavs").iterdir()) == previous
    note = output / "sample_wavs" / "ordinary-note.txt"
    note.write_text("keep unless expressly forced", encoding="utf-8")
    with pytest.raises(FileExistsError):
        gen.generate_dataset(output)
    assert note.exists()
    gen.generate_dataset(output, force=True)
    assert not note.exists()
    assert (output / "features_5973.npy").is_file()
