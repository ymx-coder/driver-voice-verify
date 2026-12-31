"""校准集双阈值标定与片段级单阈值 EER 评测工具（严格禁止测试集参与校准）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve


@dataclass(frozen=True)
class ThresholdEvalResult:
    """单阈值 EER 与双阈值（reject / accept）评测结果。"""

    eer_pct: float
    eer_threshold: float
    reject_threshold: float
    accept_threshold: float
    far_at_accept_pct: float
    frr_at_accept_pct: float
    far_at_reject_pct: float
    frr_at_reject_pct: float
    manual_review_rate_pct: float
    same_speaker_pairs: int
    diff_speaker_pairs: int
    same_mean_cosine: float
    diff_mean_cosine: float


def _score_arrays(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(scores, dtype=np.float64)
    classes = np.asarray(labels)
    if values.ndim != 1 or values.shape != classes.shape or not np.isfinite(values).all():
        raise ValueError("分数和标签必须是等长的一维数组，分数须为有限值。")
    if not np.array_equal(np.unique(classes), [0, 1]):
        raise ValueError("样本对必须同时包含同人（1）和异人（0），且不得含其他标签。")
    return values, classes.astype(np.int32)


def _check_thresholds(reject: float, accept: float) -> None:
    if not 0 <= reject < accept <= 1:
        raise ValueError("复核区间须满足 0 ≤ reject < accept ≤ 1。")


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """扫描单阈值 ROC，在 FAR−FRR 换号的相邻点间线性插值。"""
    values, classes = _score_arrays(scores, labels)
    fpr, tpr, thresholds = roc_curve(classes, values, drop_intermediate=False)
    # sklearn 用 +inf 表示全拒绝端点。处理所有分数相同时也应输出有限阈值。
    thresholds[0] = np.nextafter(values.max(), np.inf)
    delta = fpr - (1.0 - tpr)
    right = int(np.searchsorted(delta, 0))
    left = right - 1
    weight = -delta[left] / (delta[right] - delta[left])
    eer = fpr[left] + weight * (fpr[right] - fpr[left])
    threshold = thresholds[left] + weight * (thresholds[right] - thresholds[left])
    return float(eer), float(threshold)


def evaluate_dual_thresholds(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    reject_threshold: float = 0.38,
    accept_threshold: float = 0.62,
) -> ThresholdEvalResult:
    """在指定集合（校准集或独立测试集）上评估 EER 与双阈值策略表现。"""
    _check_thresholds(reject_threshold, accept_threshold)
    y_score, y_true = _score_arrays(scores, labels)
    same = y_score[y_true == 1]
    diff = y_score[y_true == 0]

    eer, eer_thr = compute_eer(y_score, y_true)
    far_accept = float(np.mean(diff >= accept_threshold)) * 100.0
    frr_accept = float(np.mean(same < accept_threshold)) * 100.0
    far_reject = float(np.mean(diff >= reject_threshold)) * 100.0
    frr_reject = float(np.mean(same < reject_threshold)) * 100.0
    review_rate = (
        float(np.mean((y_score >= reject_threshold) & (y_score < accept_threshold))) * 100.0
    )

    return ThresholdEvalResult(
        eer_pct=round(eer * 100.0, 3),
        eer_threshold=round(eer_thr, 4),
        reject_threshold=round(reject_threshold, 4),
        accept_threshold=round(accept_threshold, 4),
        far_at_accept_pct=round(far_accept, 3),
        frr_at_accept_pct=round(frr_accept, 3),
        far_at_reject_pct=round(far_reject, 3),
        frr_at_reject_pct=round(frr_reject, 3),
        manual_review_rate_pct=round(review_rate, 3),
        same_speaker_pairs=len(same),
        diff_speaker_pairs=len(diff),
        same_mean_cosine=round(float(np.mean(same)), 4),
        diff_mean_cosine=round(float(np.mean(diff)), 4),
    )


def recommend_dual_thresholds_on_calibration(
    cal_scores: np.ndarray,
    cal_labels: np.ndarray,
    *,
    target_far_accept: float = 0.012,
    target_frr_reject: float = 0.010,
    min_review_margin: float = 0.0,
) -> tuple[float, float]:
    """在落盘的四位小数网格上求解，避免分位数取整后把同分样本错分。

    接受边界含等号，拒绝边界不含。先满足异人误通过预算，再按 FRR 预算与最小复核保护带宽
    确定拒绝下界，防止未见测试说话人出现轻度域偏移时被直接误拒。
    """
    if not 0 <= target_far_accept < 1 or not 0 <= target_frr_reject < 1:
        raise ValueError("目标错误率必须属于 [0, 1)。")
    if not 0 <= min_review_margin < 1:
        raise ValueError("复核保护带宽必须属于 [0, 1)。")
    values, classes = _score_arrays(cal_scores, cal_labels)
    same = np.sort(values[classes == 1])
    diff = np.sort(values[classes == 0])
    grid = np.arange(10001) / 10000
    false_accepts = len(diff) - np.searchsorted(diff, grid, side="left")
    false_rejects = np.searchsorted(same, grid, side="left")
    valid_accept = np.flatnonzero(false_accepts <= target_far_accept * len(diff))
    valid_reject = np.flatnonzero(false_rejects <= target_frr_reject * len(same))
    upper = max(1, int(valid_accept[0])) if valid_accept.size else len(grid) - 1
    margin_steps = max(1, int(round(min_review_margin * 10000)))
    max_lower = max(0, upper - margin_steps)
    lower = min(max_lower, int(valid_reject[-1])) if valid_reject.size else 0
    return float(grid[lower]), float(grid[upper])


def save_calibrated_thresholds(
    path: Path,
    *,
    reject_threshold: float,
    accept_threshold: float,
    cal_eval: ThresholdEvalResult,
    source_split: str = "cal",
    encoder_id: str | None = None,
) -> None:
    """将校准集标定出的双阈值持久化，供线上流水线与独立测试集实际加载使用。"""
    _check_thresholds(reject_threshold, accept_threshold)
    if source_split != "cal":
        raise ValueError("仅允许用 cal 校准集生成阈值文件。")
    if (reject_threshold, accept_threshold) != (
        cal_eval.reject_threshold,
        cal_eval.accept_threshold,
    ):
        raise ValueError("保存的阈值与评测工作点不一致。")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_split": source_split,
        "encoder_id": encoder_id,
        "reject_threshold": round(float(reject_threshold), 4),
        "accept_threshold": round(float(accept_threshold), 4),
        "calibration_far_at_accept_pct": cal_eval.far_at_accept_pct,
        "calibration_frr_at_reject_pct": cal_eval.frr_at_reject_pct,
        "calibration_eer_pct": cal_eval.eer_pct,
        "calibration_manual_review_rate_pct": cal_eval.manual_review_rate_pct,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_calibrated_thresholds(
    path: Path, *, encoder_id: str | None = None
) -> tuple[float, float] | None:
    """加载校准集生成的双阈值文件；不存在时返回 None。"""
    if not Path(path).exists():
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("source_split") != "cal":
        raise ValueError("阈值文件未标明来源为 cal 校准集。")
    # 旧文件来自本地演示编码器，不能无条件套用到另一套向量空间。
    saved_encoder = data.get("encoder_id")
    if (
        encoder_id
        and saved_encoder != encoder_id
        and not (saved_encoder is None and encoder_id.startswith("local_mock:"))
    ):
        raise ValueError("阈值与当前声纹编码器不匹配，请对当前模型重新校准。")
    reject, accept = float(data["reject_threshold"]), float(data["accept_threshold"])
    _check_thresholds(reject, accept)
    return reject, accept


def build_driver_verification_pairs(
    embeddings: np.ndarray,
    speaker_ids: list[str],
    speaker_roles: list[str],
    *,
    enroll_utts_per_driver: int = 4,
    recording_ids: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """构造网约车司机核验样本对（司机注册模板 vs 同司机其余片段 / 乘客与异司机片段）。

    注意：用于构建注册模板的片段严格排除在评测探测集之外，杜绝同片段自我比对泄漏。
    """
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if embeddings.ndim != 2 or len(embeddings) != len(speaker_ids) or enroll_utts_per_driver < 1:
        raise ValueError("向量、说话人数量或注册条数无效。")
    if recording_ids is not None and len(recording_ids) != len(speaker_ids):
        raise ValueError("每个片段应有对应的原始录音编号。")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-8):
        raise ValueError("声纹向量无效。")
    embeddings = embeddings / norms
    by_speaker: dict[str, list[int]] = {}
    role_by_speaker: dict[str, str] = {}
    for idx, (spk, role) in enumerate(zip(speaker_ids, speaker_roles, strict=True)):
        if role not in {"driver", "passenger"} or role_by_speaker.get(spk, role) != role:
            raise ValueError("配对仅支持身份一致的司机和乘客。")
        by_speaker.setdefault(spk, []).append(idx)
        role_by_speaker[spk] = role

    drivers = sorted(s for s, r in role_by_speaker.items() if r == "driver")
    templates: dict[str, np.ndarray] = {}
    probe_indices_by_spk: dict[str, list[int]] = {}

    # 同一录音切出的相邻片段会共享车厢背景声。注册录音整条退出探测池，
    # 同车乘客也不能再充当异人样本，避免同一条录音在注册和测评中重复利用。
    enrollment_recordings = (
        {recording_ids[by_speaker[d][0]] for d in drivers} if recording_ids else set()
    )
    enrolled_count = 0
    for drv in drivers:
        idxs = by_speaker[drv]
        if recording_ids:
            enrolled = [i for i in idxs if recording_ids[i] == recording_ids[idxs[0]]][
                :enroll_utts_per_driver
            ]
            probes = [i for i in idxs if recording_ids[i] not in enrollment_recordings]
        else:
            n_enroll = min(enroll_utts_per_driver, max(1, len(idxs) // 4))
            enrolled, probes = idxs[:n_enroll], idxs[n_enroll:]
        if not probes:
            raise ValueError(f"司机 {drv} 没有独立探测片段。")
        enrolled_count += len(enrolled)
        enroll_embs = embeddings[enrolled]
        centroid = enroll_embs.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm <= 1e-8:
            raise ValueError("注册向量相互抵消，无法构造模板。")
        centroid /= norm
        templates[drv] = centroid.astype(np.float32)
        probe_indices_by_spk[drv] = probes

    for spk, role in role_by_speaker.items():
        if role == "passenger":
            probe_indices_by_spk[spk] = [
                i
                for i in by_speaker[spk]
                if not recording_ids or recording_ids[i] not in enrollment_recordings
            ]

    scores: list[float] = []
    labels: list[int] = []
    passenger_imposter_pairs = 0
    other_driver_imposter_pairs = 0

    for drv, tmpl in templates.items():
        # 同人样本对：该司机未参与注册的其余片段
        for idx in probe_indices_by_spk[drv]:
            scores.append(float(np.dot(embeddings[idx], tmpl)))
            labels.append(1)

        # 异人样本对：同集内乘客语音 + 其他司机语音
        for other_spk, p_idxs in probe_indices_by_spk.items():
            if other_spk == drv:
                continue
            is_psg = role_by_speaker[other_spk] == "passenger"
            for idx in p_idxs:
                scores.append(float(np.dot(embeddings[idx], tmpl)))
                labels.append(0)
                if is_psg:
                    passenger_imposter_pairs += 1
                else:
                    other_driver_imposter_pairs += 1

    meta = {
        "drivers_count": len(drivers),
        "enrollment_segments": enrolled_count,
        "enrollment_recordings": len(enrollment_recordings),
        "probe_segments": sum(map(len, probe_indices_by_spk.values())),
        "same_pairs": int(sum(labels)),
        "diff_pairs": int(len(labels) - sum(labels)),
        "passenger_imposter_pairs": passenger_imposter_pairs,
        "other_driver_imposter_pairs": other_driver_imposter_pairs,
    }
    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int32), meta
