"""用不同频率的合成波形检查标注切片、分组与声纹加载，不衡量分类效果。"""

import csv
from pathlib import Path

import numpy as np
import pytest

from driver_voice_verify.audio import write_wav_pcm16
from driver_voice_verify.data.corpus import load_dataset
from driver_voice_verify.data.labeled import import_segments, iter_waveforms
from driver_voice_verify.evaluation.segments import extract_embeddings


def _fixture(tmp_path: Path, *, change: dict[str, str] | None = None) -> Path:
    rows = []
    for split in ("train", "val", "cal", "test"):
        for role in ("driver", "driver", "passenger", "nav_tts"):
            n = len(rows)
            path = tmp_path / f"{n}.wav"
            samples = np.sin(np.arange(16000) * (200 + n) * 2 * np.pi / 16000)
            write_wav_pcm16(path, samples.astype(np.float32) * 0.1, sample_rate=16000)
            rows.append(
                dict(
                    path=path.name,
                    recording_id=f"R{n}",
                    speaker_id=f"{role}-{split}",
                    speaker_role=role,
                    split=split,
                    start_sec="0.1",
                    end_sec="0.6",
                )
            )
    rows[-1].update(change or {})
    manifest = tmp_path / "labels.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return manifest


def test_labeled_features_and_original_pcm(tmp_path: Path):
    folder = tmp_path / "out"
    manifest = _fixture(tmp_path)
    summary = import_segments(manifest, folder)
    assert summary["total_segments"] == 16
    rows, matrix = load_dataset(folder)
    assert matrix.shape == (16, 64, 149)
    assert rows[0].duration_sec == 0.5
    assert not list(folder.glob("*.wav"))

    class WaveEncoder:
        mode = "campp_onnx"
        requires_waveform = True

        def extract_waveform(self, pcm, *, sample_rate):
            assert sample_rate == 16000 and pcm.shape == (8000,)
            return np.ones(192)

    vectors = extract_embeddings(WaveEncoder(), folder, rows, matrix, [12, 13], audio_root=tmp_path)
    assert vectors.shape == (2, 192)
    with pytest.raises(FileExistsError):
        import_segments(manifest, folder)
    (tmp_path / "0.wav").write_bytes((tmp_path / "1.wav").read_bytes())
    with pytest.raises(ValueError, match="已改变"):
        next(iter_waveforms(rows, tmp_path))


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"speaker_id": "nav_tts-train"}, AssertionError, "说话人跨集"),
        ({"recording_id": "R1"}, AssertionError, "录音跨集"),
        ({"path": "0.wav"}, ValueError, "音频重复"),
        ({"path": "../other.wav"}, ValueError, "相对路径"),
        ({"end_sec": "2"}, ValueError, "超界"),
        ({"path": "14.wav", "recording_id": "R14"}, ValueError, "重叠"),
    ],
)
def test_invalid_rows_leave_no_artifacts(tmp_path: Path, change, error, message):
    folder = tmp_path / "out"
    with pytest.raises(error, match=message):
        import_segments(_fixture(tmp_path, change=change), folder)
    assert not list(folder.iterdir())
