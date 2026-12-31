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
from driver_voice_verify.verification.calibrator import (
    build_driver_verification_pairs_detailed,
)

FIXED_THRESHOLDS = (0.38, 0.62)


@torch.no_grad()
def eval_broadcast_filter_on_test(
    model: TinyAudioCNN,
    segments: list[SegmentMetadata],
    features: np.ndarray,
    *,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """预切片过滤评测。空类指标为 None（无样本），不以 0.0% 掩盖分母缺失。

    除片段级比率外同时报告独立底音口径：导航片段多为同一底音的复制混音，
    片段数分母会夸大独立样本量，故给出 distinct source 数与逐底音宏平均过滤率。
    """
    if isinstance(threshold, bool) or not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"过滤阈值必须属于 [0, 1]，实际为 {threshold}。")
    test_idx = [i for i, s in enumerate(segments) if s.split == "test"]
    if not test_idx:
        return {
            "evaluation_scope": "pre_sliced_ground_truth_segments",
            "test_segments_total": 0,
            "threshold": threshold,
            "natural_speech_recall_pct": None,
            "natural_speech_precision_pct": None,
            "driver_speech_recall_pct": None,
            "passenger_speech_recall_pct": None,
            "nontarget_filter_rate_pct": None,
            "overall_accuracy_pct": None,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "independent_sources": {"natural": 0, "navigation": 0},
            "navigation_source_level_filter_rate_pct": None,
            "denominator_note": "测试集为空，全部比率无样本（None），不是 0%。",
        }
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

    def _pct(num: int, den: int) -> float | None:
        return round(100.0 * num / den, 2) if den else None

    test_roles = [segments[i].speaker_role for i in test_idx]
    driver_mask = np.array([r == "driver" for r in test_roles])
    passenger_mask = np.array([r == "passenger" for r in test_roles])

    def _source_key(i: int) -> str:
        seg = segments[i]
        return getattr(seg, "source_sha256", None) or seg.recording_id

    natural_sources = {_source_key(i) for i in test_idx if segments[i].is_natural_speech}
    nav_by_source: dict[str, list[int]] = {}
    for pos, i in enumerate(test_idx):
        if not segments[i].is_natural_speech:
            nav_by_source.setdefault(_source_key(i), []).append(pos)
    if nav_by_source:
        per_source = [
            float(np.mean(preds[positions] == 0)) for positions in nav_by_source.values()
        ]
        nav_source_rate: float | None = round(100.0 * float(np.mean(per_source)), 2)
    else:
        nav_source_rate = None

    return {
        "evaluation_scope": "pre_sliced_ground_truth_segments",
        "test_segments_total": len(test_idx),
        "threshold": threshold,
        "natural_speech_recall_pct": _pct(int(tp), int(tp + fn)),
        "natural_speech_precision_pct": _pct(int(tp), int(tp + fp)),
        "driver_speech_recall_pct": _pct(
            int((preds[driver_mask] == 1).sum()), int(driver_mask.sum())
        ),
        "passenger_speech_recall_pct": _pct(
            int((preds[passenger_mask] == 1).sum()), int(passenger_mask.sum())
        ),
        "nontarget_filter_rate_pct": _pct(int(tn), int(tn + fp)),
        "overall_accuracy_pct": _pct(int(tp + tn), len(test_y)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "independent_sources": {
            "natural": len(natural_sources),
            "navigation": len(nav_by_source),
        },
        "navigation_segments_per_source": (
            round(sum(len(v) for v in nav_by_source.values()) / len(nav_by_source), 2)
            if nav_by_source
            else None
        ),
        "navigation_source_level_filter_rate_pct": nav_source_rate,
        "denominator_note": (
            "片段级过滤率分母为复制混音片段数；独立底音口径见 independent_sources "
            "与 navigation_source_level_filter_rate_pct（逐底音宏平均）。"
            "空类比率为 None（无样本）。"
        ),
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
    """逐段提取并逐段核对 mode+encoder_id，中途降级/换坐标立即报错。"""
    if isinstance(indices, (str, bytes)) or any(
        isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in indices
    ):
        raise ValueError("indices 必须为整数列表。")
    indices = [int(i) for i in indices]
    if len(set(indices)) != len(indices):
        raise ValueError("indices 不得重复。")
    if any(i < 0 or i >= len(segments) for i in indices):
        raise ValueError("indices 越界。")
    if not indices:
        return np.empty((0, 192), dtype=np.float32)
    initial = (getattr(campp, "mode", None), getattr(campp, "encoder_id", None))

    def _checked(vec: np.ndarray, mode: str, encoder_id: str) -> np.ndarray:
        if (mode, encoder_id) != initial:
            raise RuntimeError(
                f"提取时编码器发生切换 {initial} -> {(mode, encoder_id)}，终止跨模型比对。"
            )
        return vec

    if campp.requires_waveform:
        selected = [segments[i] for i in indices]
        if any(isinstance(s, FileSegment) for s in selected):
            if audio_root is None or not all(isinstance(s, FileSegment) for s in selected):
                raise ValueError("请为人工标注片段单独指定原始音频目录。")
            waves = iter_waveforms(selected, audio_root)
        else:
            profiles = load_profiles(data_dir)
            waves = (restore_waveform(s, profiles) for s in selected)
        def _wave_meta(pcm: np.ndarray) -> tuple[np.ndarray, object, object]:
            meta = getattr(campp, "extract_waveform_with_meta", None)
            if meta is not None:
                return meta(pcm, sample_rate=16000)
            return (
                campp.extract_waveform(pcm, sample_rate=16000),
                getattr(campp, "mode", None),
                getattr(campp, "encoder_id", None),
            )

        vectors = np.stack([_checked(*_wave_meta(pcm)) for pcm in waves])
    else:
        def _emb_meta(i: int) -> tuple[np.ndarray, object, object]:
            mel = np.asarray(features[i], dtype=np.float32)
            meta = getattr(campp, "extract_embedding_with_meta", None)
            if meta is not None:
                return meta(mel)
            if not hasattr(campp, "extract_embedding"):
                return (
                    campp.extract_batch(mel[None])[0],
                    getattr(campp, "mode", None),
                    getattr(campp, "encoder_id", None),
                )
            return (
                campp.extract_embedding(mel),
                getattr(campp, "mode", None),
                getattr(campp, "encoder_id", None),
            )

        vectors = np.stack([_checked(*_emb_meta(i)) for i in indices])
    if vectors.shape != (len(indices), 192) or not np.isfinite(vectors).all():
        raise ValueError("声纹编码器必须为每个片段返回 192 维有限向量。")
    return vectors


def _operating_point(
    scores: np.ndarray,
    labels: np.ndarray,
    thresholds: tuple[float, float],
    *,
    imposter_roles: list[str] | None = None,
    source_split: str | None = None,
):
    """保留原始分子和分母，区分单阈值拒绝率与双阈值下的自动拒绝率及分角色 FAR。"""
    low, high = thresholds
    measured = evaluate_dual_thresholds(
        scores,
        labels,
        reject_threshold=low,
        accept_threshold=high,
        imposter_roles=imposter_roles,
        source_split=source_split,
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


def _filtered_conditional_metrics(
    *,
    filter_model: TinyAudioCNN | None,
    filter_threshold: float,
    features: np.ndarray,
    indices: list[int],
    scores: np.ndarray,
    labels: np.ndarray,
    pair_probe_positions: list[int],
    thresholds: tuple[float, float],
) -> dict[str, Any]:
    """部署链路口径：探测片段先过 TinyAudioCNN 过滤，未通过者不进入声纹比对。

    给出两种分母：条件口径（仅通过过滤的配对）与部署无条件口径（全部配对，
    被过滤的冒充者不可能误接受、被过滤的同人计为未接受）。注册模板不经过滤，
    与线上注册路径一致。无过滤模型时显式标注不可用，不冒充部署 FAR。
    """
    base: dict[str, Any] = {
        "scope": "probe_segments_passing_broadcast_filter",
        "filter_threshold": filter_threshold,
    }
    if filter_model is None:
        return {
            **base,
            "available": False,
            "reason": "未提供 TinyAudioCNN 过滤模型，标定 FAR 为真值未过滤口径，非部署链路 FAR。",
        }
    if not 0.0 <= filter_threshold <= 1.0:
        raise ValueError(f"过滤阈值必须属于 [0, 1]，实际为 {filter_threshold}。")
    filter_model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch = indices[start : start + 128]
            x = torch.from_numpy(features[batch].astype(np.float32)).unsqueeze(1)
            probs.extend(filter_model.predict_natural_speech_prob(x).cpu().tolist())
    passed_by_position = [prob >= filter_threshold for prob in probs]
    pair_passed = np.array(
        [passed_by_position[pos] for pos in pair_probe_positions], dtype=bool
    )
    low, high = thresholds
    values = scores.astype(np.float64)
    same = labels == 1
    diff = labels == 0

    def _rate(num: int, den: int) -> float | None:
        return round(100.0 * num / den, 3) if den else None

    fa_passed = int((diff & pair_passed & (values >= high)).sum())
    fr_passed = int((same & pair_passed & (values < low)).sum())
    return {
        **base,
        "available": True,
        "probe_segments_total": len(indices),
        "probe_segments_passed_filter": int(sum(passed_by_position)),
        "same_pairs_total": int(same.sum()),
        "same_pairs_passed_filter": int((same & pair_passed).sum()),
        "diff_pairs_total": int(diff.sum()),
        "diff_pairs_passed_filter": int((diff & pair_passed).sum()),
        "false_accepts_after_filter": fa_passed,
        "false_rejects_after_filter": fr_passed,
        # 条件口径：已通过过滤、真正进入比对的配对中的错误率
        "conditional_far_at_accept_pct": _rate(fa_passed, int((diff & pair_passed).sum())),
        "conditional_frr_at_reject_pct": _rate(fr_passed, int((same & pair_passed).sum())),
        # 部署无条件口径：被过滤冒充者不误接受；被过滤同人未被接受（含过滤误杀）
        "deployment_far_at_accept_pct": _rate(fa_passed, int(diff.sum())),
        "deployment_same_not_accepted_pct": _rate(
            int((same & (~pair_passed | (values < high))).sum()), int(same.sum())
        ),
    }


def calibrate_and_eval_speaker_verification(
    *,
    campp: CAMPlusPlusAdapter,
    segments: list[SegmentMetadata],
    features: np.ndarray,
    data_dir: Path,
    thresholds_artifact_path: Path,
    audio_root: Path | None = None,
    filter_model: TinyAudioCNN | None = None,
    filter_threshold: float = 0.50,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """按顺序先标定后冻结，写完阈值文件才从测试集取出声纹。

    标定配对取自真值自然语音、未经过播报过滤，报告中显式标注该口径；
    传入 filter_model 时另行给出过滤后条件/部署口径指标。
    """
    reports: dict[str, dict[str, Any]] = {}
    thresholds: tuple[float, float] | None = None
    for split in ("cal", "test"):
        indices = [i for i, s in enumerate(segments) if s.split == split and s.is_natural_speech]
        vectors = extract_embeddings(
            campp, data_dir, segments, features, indices, audio_root=audio_root
        )
        source_hashes = [getattr(segments[i], "source_sha256", None) for i in indices]
        scores, labels, counts, pair_roles, pair_probes = (
            build_driver_verification_pairs_detailed(
                embeddings=vectors,
                speaker_ids=[segments[i].speaker_id for i in indices],
                speaker_roles=[segments[i].speaker_role for i in indices],
                recording_ids=[segments[i].recording_id for i in indices],
                source_sha256s=source_hashes if any(source_hashes) else None,
            )
        )
        if split == "cal":
            thresholds = recommend_dual_thresholds_on_calibration(
                scores, labels, min_review_margin=0.22
            )
        if thresholds is None:
            raise RuntimeError("测试前必须先用校准集确定双阈值。")
        measured, calibrated = _operating_point(
            scores, labels, thresholds, imposter_roles=pair_roles, source_split=split
        )
        if split == "cal":
            save_calibrated_thresholds(
                thresholds_artifact_path,
                reject_threshold=thresholds[0],
                accept_threshold=thresholds[1],
                cal_eval=measured,
                encoder_id=campp.encoder_id,
                actual_splits=[segments[i].split for i in indices],
            )
            calibrated["artifact_path"] = thresholds_artifact_path.name
            calibrated["targets_met"] = (
                calibrated["false_accepts"] <= 0.012 * counts["diff_pairs"]
                and calibrated["false_rejects"] <= 0.010 * counts["same_pairs"]
            )
        _, fixed = _operating_point(
            scores, labels, FIXED_THRESHOLDS, imposter_roles=pair_roles, source_split=split
        )
        key = "calibrated_operating_point" if split == "cal" else "applied_calibrated_thresholds"
        reports[split] = {
            "split": split,
            "natural_segments_evaluated": len(indices),
            "pair_stats": counts,
            "eer_pct": measured.eer_pct,
            "eer_threshold": measured.eer_threshold,
            "same_mean_cosine": measured.same_mean_cosine,
            "diff_mean_cosine": measured.diff_mean_cosine,
            "calibration_scope": "ground_truth_natural_speech_pairs_unfiltered",
            "calibration_scope_note": (
                "配对取自真值自然语音，未经过 TinyAudioCNN 播报过滤；"
                "far_at_accept_pct 为未过滤口径，不是部署链路 FAR。"
                "部署口径见 filtered_conditional。"
            ),
            "filtered_conditional": _filtered_conditional_metrics(
                filter_model=filter_model,
                filter_threshold=filter_threshold,
                features=features,
                indices=indices,
                scores=scores,
                labels=labels,
                pair_probe_positions=pair_probes,
                thresholds=thresholds,
            ),
            key: calibrated,
            "fixed_reference_038_062": fixed,
        }
    return reports["cal"], reports["test"]
