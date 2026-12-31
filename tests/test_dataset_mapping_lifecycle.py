"""Invalid feature validation must release local file mappings."""

from __future__ import annotations

import numpy as np
import pytest

from driver_voice_verify.data import corpus
from driver_voice_verify.schemas import SegmentMetadata


@pytest.fixture
def dataset(tmp_path):
    rows = [
        SegmentMetadata(
            segment_id=f"s-{i}",
            recording_id=f"r-{i}",
            speaker_id=f"p-{i}",
            speaker_role="nav_tts",
            is_natural_speech=0,
            split=split,
            snr_db=10,
            seed=i,
        )
        for i, split in enumerate(("train", "val", "cal", "test"))
    ]
    meta = tmp_path / "segments_5973.jsonl"
    meta.write_text("\n".join(row.model_dump_json() for row in rows), encoding="utf-8")
    return tmp_path, tmp_path / "features_5973.npy"


@pytest.mark.parametrize("kind", ["shape", "dtype", "nan", "inf"])
def test_invalid_dataset_releases_mapping_before_retry(dataset, monkeypatch, kind):
    directory, path = dataset
    if kind == "shape":
        result = np.zeros((4, 32, 149), dtype=np.float32)
    elif kind == "dtype":
        result = np.zeros((4, 64, 149), dtype=np.int16)
    else:
        result = np.random.default_rng(5).normal(size=(4, 64, 149)).astype(np.float32)
        result[-1, -1, -1] = float(kind)
    np.save(path, result)
    original = np.load
    maps = []

    def track(*args, **kwargs):
        value = original(*args, **kwargs)
        maps.append(value)
        return value

    with monkeypatch.context() as context:
        context.setattr(corpus.np, "load", track)
        with pytest.raises(ValueError) as error:
            corpus.load_dataset(directory)
        assert error.value is not None
        try:
            # A caller retaining the exception must still be able to replace the file.
            path.unlink()
            assert len(maps) == 1 and maps[0]._mmap.closed
        finally:
            for mmap in maps:
                mmap._mmap.close()
    np.save(path, np.random.default_rng(6).normal(size=(4, 64, 149)).astype(np.float32))
    rows, features = corpus.load_dataset(directory)
    try:
        assert len(rows) == 4 and features.shape == (4, 64, 149)
        assert not features._mmap.closed
        assert not features.flags.writeable and np.isfinite(features[0, 0, 0])
    finally:
        features._mmap.close()
