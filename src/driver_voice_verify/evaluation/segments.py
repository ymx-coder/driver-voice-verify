"""预切片评测。播报分类使用全部测试片段，声纹配对仅使用标注的自然对话。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from driver_voice_verify.adapters import CAMPlusPlusAdapter
from driver_voice_verify.data.corpus import load_profiles, restore_waveform
from driver_voice_verify.data.labeled import FileSegment, iter_waveforms
from driver_voice_verify.models import TinyAudioCNN
from driver_voice_verify.schemas import SegmentMetadata
from driver_voice_verify.verification import (
    evaluate_dual_thresholds,
    recommend_dual_thresholds_on_calibration,
    save_calibrated_thresholds,
)
from driver_voice_verify.verification.calibrator import build_driver_verification_pairs_with_roles

FIXED_THRESHOLDS = (0.38, 0.62)


@torch.no_grad()
def eval_broadcast_filter_on_test(
    model: TinyAudioCNN,
    segments: list[SegmentMetadata],
    features: np.ndarray,
    *,
    threshold: float = 0.50,
) -> dict[str, Any]:
    test_idx = [i for i, s in enumerate(segments) if s.split == "test"]
    test_x = torch.from_numpy(features[test_idx].astype(np.float32)).unsqueeze(1)
    test_y = np.array([segments[i].is_natural_speech for i in test_idx], dtype=np.int64)

    model.eval()
    probs_list: list[np.ndarray] = []
    for start in range(0, len(test_idx), 128):
        probs_list.append(
            model.predict_natural_speech_prob(test_x[start : start + 128]).cpu().numpy()
        )
    probs = np.concatenate(probs_list, axis=0)
    preds = (probs >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(test_y, preds, labels=[0, 1]).ravel()
    natural_recall = float(tp / max(tp + fn, 1)) * 100.0
    nontarget_filter_rate = float(tn / max(tn + fp, 1)) * 100.0
    accuracy = float((tp + tn) / max(len(test_y), 1)) * 100.0

    test_roles = [segments[i].speaker_role for i in test_idx]
    driver_mask = np.array([r == "driver" for r in test_roles])
    passenger_mask = np.array([r == "passenger" for r in test_roles])

    return {
        "evaluation_scope": "pre_sliced_ground_truth_segments",
        "test_segments_total": len(test_idx),
        "threshold": threshold,
        "natural_speech_recall_pct": round(natural_recall, 2),
        "natural_speech_precision_pct": round(100 * float(tp / (tp + fp)), 2) if tp + fp else None,
        "driver_speech_recall_pct": round(float(np.mean(preds[driver_mask] == 1)) * 100.0, 2)
        if driver_mask.any()
        else None,
        "passenger_speech_recall_pct": round(float(np.mean(preds[passenger_mask] == 1)) * 100.0, 2)
        if passenger_mask.any()
        else None,
        "nontarget_filter_rate_pct": round(nontarget_filter_rate, 2),
        "overall_accuracy_pct": round(accuracy, 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def extract_embeddings(
    campp: CAMPlusPlusAdapter,
    data_dir: Path,
    segments: list[SegmentMetadata],
    features: np.ndarray,
    indices: list[int],
    *,
    audio_root: Path | None = None,
) -> np.ndarray:
    """预训练 CAM++ 按模型前端处理 PCM，本地演示编码器复用缓存的 64 维频谱。"""
    initial_mode = campp.mode
    if campp.requires_waveform:
        selected = [segments[i] for i in indices]
        if any(isinstance(s, FileSegment) for s in selected):
            if audio_root is None or not all(isinstance(s, FileSegment) for s in selected):
                raise ValueError("请为人工标注片段单独指定原始音频目录。")
            waves = iter_waveforms(selected, audio_root)
        else:
            profiles = load_profiles(data_dir)
            waves = (restore_waveform(s, profiles) for s in selected)
        vectors = np.stack([campp.extract_waveform(pcm, sample_rate=16000) for pcm in waves])
    else:
        vectors = campp.extract_batch(features[indices].astype(np.float32))
    if vectors.shape != (len(indices), 192) or not np.isfinite(vectors).all():
        raise ValueError("声纹编码器必须为每个片段返回 192 维有限向量。")
    if initial_mode != campp.mode:
        raise RuntimeError("提取时编码器发生切换，终止跨模型的声纹比对。")
    return vectors


def _operating_point(
    scores: np.ndarray,
    labels: np.ndarray,
    thresholds: tuple[float, float],
    *,
    imposter_roles: list[str] | None = None,
):
    """保留原始分子和分母，区分单阈值拒绝率与双阈值下的自动拒绝率及分角色 FAR。"""
    low, high = thresholds
    measured = evaluate_dual_thresholds(
        scores,
        labels,
        reject_threshold=low,
        accept_threshold=high,
        imposter_roles=imposter_roles,
    )
    values = scores.astype(np.float64)
    return measured, {
        "reject_threshold": low,
        "accept_threshold": high,
        "far_at_accept_pct": measured.far_at_accept_pct,
        "frr_at_accept_pct": measured.frr_at_accept_pct,
        "frr_at_reject_pct": measured.frr_at_reject_pct,
        "manual_review_rate_pct": measured.manual_review_rate_pct,
        "same_manual_review_rate_pct": measured.same_manual_review_rate_pct,
        "diff_manual_review_rate_pct": measured.diff_manual_review_rate_pct,
        "passenger_far_at_accept_pct": measured.passenger_far_at_accept_pct,
        "other_driver_far_at_accept_pct": measured.other_driver_far_at_accept_pct,
        "false_accepts": int(((labels == 0) & (values >= high)).sum()),
        "false_rejects": int(((labels == 1) & (values < low)).sum()),
        "reviews": int(((values >= low) & (values < high)).sum()),
    }


def calibrate_and_eval_speaker_verification(
    *,
    campp: CAMPlusPlusAdapter,
    segments: list[SegmentMetadata],
    features: np.ndarray,
    data_dir: Path,
    thresholds_artifact_path: Path,
    audio_root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按顺序先标定后冻结，写完阈值文件才从测试集取出声纹。"""
    reports: dict[str, dict[str, Any]] = {}
    thresholds: tuple[float, float] | None = None
    for split in ("cal", "test"):
        indices = [i for i, s in enumerate(segments) if s.split == split and s.is_natural_speech]
        vectors = extract_embeddings(
            campp, data_dir, segments, features, indices, audio_root=audio_root
        )
        source_hashes = [getattr(segments[i], "source_sha256", None) for i in indices]
        scores, labels, counts, pair_roles = build_driver_verification_pairs_with_roles(
            embeddings=vectors,
            speaker_ids=[segments[i].speaker_id for i in indices],
            speaker_roles=[segments[i].speaker_role for i in indices],
            recording_ids=[segments[i].recording_id for i in indices],
            source_sha256s=source_hashes if any(source_hashes) else None,
        )
        if split == "cal":
            thresholds = recommend_dual_thresholds_on_calibration(
                scores, labels, min_review_margin=0.22
            )
        if thresholds is None:
            raise RuntimeError("测试前必须先用校准集确定双阈值。")
        measured, calibrated = _operating_point(
            scores, labels, thresholds, imposter_roles=pair_roles
        )
        if split == "cal":
            save_calibrated_thresholds(
                thresholds_artifact_path,
                reject_threshold=thresholds[0],
                accept_threshold=thresholds[1],
                cal_eval=measured,
                encoder_id=campp.encoder_id,
            )
            calibrated["artifact_path"] = thresholds_artifact_path.name
            calibrated["targets_met"] = (
                calibrated["false_accepts"] <= 0.012 * counts["diff_pairs"]
                and calibrated["false_rejects"] <= 0.010 * counts["same_pairs"]
            )
        _, fixed = _operating_point(scores, labels, FIXED_THRESHOLDS, imposter_roles=pair_roles)
        key = "calibrated_operating_point" if split == "cal" else "applied_calibrated_thresholds"
        reports[split] = {
            "split": split,
            "natural_segments_evaluated": len(indices),
            "pair_stats": counts,
            "eer_pct": measured.eer_pct,
            "eer_threshold": measured.eer_threshold,
            "same_mean_cosine": measured.same_mean_cosine,
            "diff_mean_cosine": measured.diff_mean_cosine,
            key: calibrated,
            "fixed_reference_038_062": fixed,
        }
    return reports["cal"], reports["test"]
