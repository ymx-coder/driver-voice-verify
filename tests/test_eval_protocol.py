"""评测协议回归。小型人工分数组合可直接核对每个分子和分母。"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from driver_voice_verify.audio.synth import build_speaker_profile
from driver_voice_verify.data.corpus import load_dataset
from driver_voice_verify.evaluation.segments import (
    calibrate_and_eval_speaker_verification,
    extract_embeddings,
)
from driver_voice_verify.schemas import SegmentMetadata
from driver_voice_verify.verification import (
    build_driver_verification_pairs,
    compute_eer,
    evaluate_dual_thresholds,
    load_calibrated_thresholds,
    recommend_dual_thresholds_on_calibration,
    save_calibrated_thresholds,
)


def test_eer_interpolates_ties_and_rejects_invalid_scores() -> None:
    # 两类分数完全相同，在“全部拒绝”和“全部接受”之间插值得到 50%。
    eer, threshold = compute_eer(np.array([0.5, 0.5, 0.5]), np.array([0, 1, 0]))
    assert eer == pytest.approx(0.5)
    assert np.isfinite(threshold)
    with pytest.raises(ValueError):
        compute_eer(np.array([0.5, np.nan]), np.array([1, 0]))
    with pytest.raises(ValueError):
        compute_eer(np.array([0.5, 0.3]), np.array([1, 1]))


def test_decision_interval_is_left_closed_right_open() -> None:
    scores = np.array([0.37, 0.38, 0.619, 0.62, 0.7, 0.3])
    labels = np.array([1, 1, 0, 0, 1, 0])
    metrics = evaluate_dual_thresholds(scores, labels)
    assert metrics.far_at_accept_pct == 33.333
    assert metrics.frr_at_reject_pct == 33.333
    assert metrics.frr_at_accept_pct == 66.667
    assert metrics.manual_review_rate_pct == 33.333
    with pytest.raises(ValueError):
        evaluate_dual_thresholds(scores, labels, reject_threshold=0.7, accept_threshold=0.6)


def test_ties_on_accept_boundary_do_not_exceed_false_accept_budget() -> None:
    scores = np.array([0.58, 0.58, 0.57, 0.6, 0.6, 0.6])
    labels = np.array([0, 0, 0, 1, 1, 1])
    low, high = recommend_dual_thresholds_on_calibration(scores, labels)
    result = evaluate_dual_thresholds(scores, labels, reject_threshold=low, accept_threshold=high)
    assert high > 0.58
    assert result.far_at_accept_pct == result.frr_at_reject_pct == 0


def test_threshold_artifact_is_bound_to_encoder_and_calibration_split(tmp_path: Path) -> None:
    artifact = tmp_path / "point.json"
    measurement = evaluate_dual_thresholds(np.array([0.61, 0.65]), np.array([0, 1]))
    kwargs = dict(
        reject_threshold=0.38, accept_threshold=0.62, cal_eval=measurement, encoder_id="model-A"
    )
    with pytest.raises(ValueError, match="cal"):
        save_calibrated_thresholds(artifact, source_split="test", **kwargs)
    save_calibrated_thresholds(artifact, **kwargs)
    assert load_calibrated_thresholds(artifact, encoder_id="model-A") == (0.38, 0.62)
    with pytest.raises(ValueError, match="编码器"):
        load_calibrated_thresholds(artifact, encoder_id="model-B")


def test_recording_disjoint_probes_exclude_passenger_from_enrollment_trip() -> None:
    vectors = np.zeros((5, 192))
    vectors[:, :2] = [[2, 0], [2, 0], [0, 2], [3, 0], [0, 3]]
    scores, labels, counts = build_driver_verification_pairs(
        vectors,
        ["D", "D", "P", "D", "P"],
        ["driver", "driver", "passenger", "driver", "passenger"],
        recording_ids=["trip-a", "trip-a", "trip-a", "trip-b", "trip-b"],
        enroll_utts_per_driver=1,
    )
    assert counts["enrollment_segments"] == 1
    assert counts["probe_segments"] == 2
    np.testing.assert_array_equal(labels, [1, 0])
    np.testing.assert_allclose(scores, [1, 0])


def _metadata(split: str, index: int) -> SegmentMetadata:
    passenger = index == 2
    return SegmentMetadata(
        segment_id=f"{split}-{index}",
        recording_id=f"{split}-trip-{int(index > 0)}",
        speaker_id=f"{split}-{'P' if passenger else 'D'}",
        speaker_role="passenger" if passenger else "driver",
        is_natural_speech=1,
        split=split,
        snr_db=15,
        seed=index,
    )


def test_dataset_loader_rejects_leakage_before_training(tmp_path: Path) -> None:
    segments = [_metadata(s, 0) for s in ("train", "val", "cal", "test")]
    segments[-1].recording_id = segments[0].recording_id
    (tmp_path / "segments_5973.jsonl").write_text(
        "\n".join(s.model_dump_json() for s in segments), encoding="utf-8"
    )
    np.save(tmp_path / "features_5973.npy", np.zeros((4, 64, 149)))
    with pytest.raises(AssertionError, match="录音"):
        load_dataset(tmp_path)


def test_calibration_is_frozen_before_first_test_embedding(tmp_path: Path) -> None:
    artifact = tmp_path / "points.json"
    segments = [_metadata(split, i) for split in ("cal", "test") for i in range(3)]
    features = np.zeros((6, 64, 149), dtype=np.float32)
    features[3:] = 1

    class Encoder:
        mode = "local_mock"
        encoder_id = "local_mock:unit"
        requires_waveform = False

        def __init__(self) -> None:
            self.calls = 0

        def extract_embedding(self, features: np.ndarray) -> np.ndarray:
            is_test = features[0, 0] == 1
            assert artifact.exists() == is_test
            index = self.calls % 3
            self.calls += 1
            vector = np.zeros(192)
            vector[0 if index < 2 else int(not is_test)] = 1
            return vector

    cal, test = calibrate_and_eval_speaker_verification(
        campp=Encoder(),
        segments=segments,
        features=features,
        data_dir=tmp_path,
        thresholds_artifact_path=artifact,
    )
    assert cal["fixed_reference_038_062"]["false_accepts"] == 0
    assert test["fixed_reference_038_062"]["false_accepts"] == 1
    for key in ("reject_threshold", "accept_threshold"):
        assert test["applied_calibrated_thresholds"][key] == cal["calibrated_operating_point"][key]


def test_waveform_encoder_receives_reconstructed_pcm_not_classifier_features(
    tmp_path: Path,
) -> None:
    seg = _metadata("test", 0)
    profile = build_speaker_profile(seg.speaker_id, seg.speaker_role, seed=18)
    (tmp_path / "speakers.json").write_text(
        json.dumps({seg.speaker_id: asdict(profile)}), encoding="utf-8"
    )

    class WaveEncoder:
        mode = "campp_onnx"
        requires_waveform = True

        def extract_waveform(self, waveform: np.ndarray, *, sample_rate: int) -> np.ndarray:
            assert waveform.shape == (48000,) and sample_rate == 16000
            return np.ones(192) / np.sqrt(192)

    result = extract_embeddings(WaveEncoder(), tmp_path, [seg], np.empty((0, 64, 149)), [0])
    assert result.shape == (1, 192)


def test_benchmark_does_not_treat_early_exit_as_speaker_comparison() -> None:
    from types import SimpleNamespace

    from driver_voice_verify.evaluation.recordings import benchmark_3s_cpu_latency

    class EarlyExitPipeline:
        def verify_segment_file(self, *, audio_path, **kwargs):
            assert kwargs["decoder_backend"] == "pyav"
            assert kwargs["create_review_ticket"] is False
            return SimpleNamespace(decision="FILTERED_NON_TARGET", cosine_similarity=None)

    stats = benchmark_3s_cpu_latency(
        EarlyExitPipeline(),
        [{"speaker_role": "driver", "speaker_id": "D", "path": "test.wav"}],
        skip_cli=True,
    )
    assert stats["samples_benchmarked"] == 1
    assert stats["pyav_comparisons"]["completed"] == 0
    assert stats["pyav_comparisons"]["latency_ms"] == {}
    assert "ffmpeg_cli_subprocess_e2e_ms" not in stats


def test_manifest_rejects_non_test_benchmark_audio(tmp_path: Path) -> None:
    from driver_voice_verify.evaluation.recordings import load_manifest

    (tmp_path / "audio.wav").touch()
    (tmp_path / "trip.wav").touch()
    manifest = {
        "benchmark_3s_wavs": [
            {
                "path": "audio.wav",
                "segment_id": "train-0",
                "speaker_id": "train-D",
                "speaker_role": "driver",
            }
        ],
        "mixed_vad_eval_trips": [{"path": "trip.wav"}],
    }
    (tmp_path / "sample_wavs_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="测试集"):
        load_manifest(tmp_path, [_metadata("train", 0)])
