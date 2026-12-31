"""校准集双阈值标定与片段级单阈值 EER 评测工具（严格禁止测试集参与校准）。"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Sequence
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
    same_manual_review_rate_pct: float = 0.0
    diff_manual_review_rate_pct: float = 0.0
    passenger_far_at_accept_pct: float | None = None
    other_driver_far_at_accept_pct: float | None = None
    # 实际参与评测的 split（由调用方按真实数据传入），保存阈值时据此核验，
    # 而不是只信任 save 的 source_split 参数自报。
    source_split: str | None = None
    # 标定口径：真值自然语音配对、未经过播报过滤器；部署链路 FAR 须另行计算。
    calibration_scope: str = "ground_truth_natural_speech_pairs_unfiltered"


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
    imposter_roles: Sequence[str] | None = None,
    source_split: str | None = None,
) -> ThresholdEvalResult:
    """在指定集合（校准集或独立测试集）上评估 EER 与双阈值策略表现，含同/异人复核与分角色 FAR。"""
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
    same_review_rate = (
        float(np.mean((same >= reject_threshold) & (same < accept_threshold))) * 100.0
    )
    diff_review_rate = (
        float(np.mean((diff >= reject_threshold) & (diff < accept_threshold))) * 100.0
    )

    passenger_far: float | None = None
    other_driver_far: float | None = None
    if imposter_roles is not None:
        if len(imposter_roles) != len(y_score):
            raise ValueError("imposter_roles 长度必须与 scores 一致。")
        roles_arr = np.asarray(imposter_roles)
        psg_mask = (y_true == 0) & (roles_arr == "passenger")
        drv_mask = (y_true == 0) & (roles_arr == "driver")
        if psg_mask.any():
            passenger_far = round(float(np.mean(y_score[psg_mask] >= accept_threshold)) * 100.0, 3)
        if drv_mask.any():
            other_driver_far = round(
                float(np.mean(y_score[drv_mask] >= accept_threshold)) * 100.0, 3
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
        same_manual_review_rate_pct=round(same_review_rate, 3),
        diff_manual_review_rate_pct=round(diff_review_rate, 3),
        passenger_far_at_accept_pct=passenger_far,
        other_driver_far_at_accept_pct=other_driver_far,
        source_split=source_split,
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
    actual_splits: Sequence[str] | None = None,
) -> None:
    """使用同目录临时文件 + 校验 + os.replace 原子持久化校准双阈值。

    阈值必须绑定具体编码器。来源 split 的实际证据来自 cal_eval.source_split
    或 actual_splits（参与标定的每条片段的真实 split，生产路径必须传入）：
    任一给出时必须全为 cal；证据缺失时在产物中显式标注未核验，不冒充已核验。
    """
    _check_thresholds(reject_threshold, accept_threshold)
    if source_split != "cal":
        raise ValueError("仅允许用 cal 校准集生成阈值文件。")
    if not encoder_id:
        raise ValueError("保存校准阈值必须绑定 encoder_id，拒绝无编码器绑定的阈值文件。")
    evidence: list[str] = []
    if cal_eval.source_split is not None:
        evidence.append(cal_eval.source_split)
    if actual_splits is not None:
        if isinstance(actual_splits, (str, bytes)) or not all(
            isinstance(s, str) for s in actual_splits
        ):
            raise ValueError("actual_splits 必须为字符串序列。")
        evidence.extend(actual_splits)
    for metric in (
        cal_eval.far_at_accept_pct, cal_eval.frr_at_reject_pct, cal_eval.eer_pct,
        cal_eval.manual_review_rate_pct, cal_eval.same_manual_review_rate_pct,
        cal_eval.diff_manual_review_rate_pct, cal_eval.passenger_far_at_accept_pct,
        cal_eval.other_driver_far_at_accept_pct,
    ):
        if metric is not None and (
            isinstance(metric, bool) or not isinstance(metric, (int, float))
            or not math.isfinite(metric)
        ):
            raise ValueError("校准指标必须为有限数值。")
    if any(split != "cal" for split in evidence):
        raise ValueError("阈值实际标定数据包含 cal 以外的 split，拒绝保存。")
    if (reject_threshold, accept_threshold) != (
        cal_eval.reject_threshold,
        cal_eval.accept_threshold,
    ):
        raise ValueError("保存的阈值与评测工作点不一致。")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_split": source_split,
        "encoder_id": encoder_id,
        "calibration_scope": cal_eval.calibration_scope,
        "source_split_evidence_verified": bool(evidence),
        "calibration_scope_note": (
            "阈值在真值自然语音配对上标定，未经过 TinyAudioCNN 播报过滤；"
            "calibration_far_at_accept_pct 不是部署链路（过滤后）FAR，"
            "部署口径见评测报告的 filtered_conditional 指标。"
        ),
        "reject_threshold": round(float(reject_threshold), 4),
        "accept_threshold": round(float(accept_threshold), 4),
        "calibration_far_at_accept_pct": cal_eval.far_at_accept_pct,
        "calibration_frr_at_reject_pct": cal_eval.frr_at_reject_pct,
        "calibration_eer_pct": cal_eval.eer_pct,
        "calibration_manual_review_rate_pct": cal_eval.manual_review_rate_pct,
        "calibration_same_manual_review_rate_pct": cal_eval.same_manual_review_rate_pct,
        "calibration_diff_manual_review_rate_pct": cal_eval.diff_manual_review_rate_pct,
    }
    if cal_eval.passenger_far_at_accept_pct is not None:
        payload["calibration_passenger_far_at_accept_pct"] = cal_eval.passenger_far_at_accept_pct
    if cal_eval.other_driver_far_at_accept_pct is not None:
        payload["calibration_other_driver_far_at_accept_pct"] = (
            cal_eval.other_driver_far_at_accept_pct
        )
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(serialized)
            tmp.flush()
            os.fsync(tmp.fileno())
        json.loads(tmp_path.read_text(encoding="utf-8"))
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def load_calibrated_thresholds(
    path: Path, *, encoder_id: str | None = None
) -> tuple[float, float] | None:
    """加载校准集生成的双阈值文件；不存在时返回 None。"""
    if not Path(path).exists():
        return None
    if not encoder_id:
        raise ValueError("加载校准阈值必须指定当前 encoder_id，拒绝无绑定加载。")
    raw = Path(path).read_bytes()
    if len(raw) > 1_048_576:
        raise ValueError("阈值文件异常过大。")
    def _reject_constant(value: str) -> object:
        raise ValueError(f"阈值文件含非标准 JSON 常量 {value}。")
    try:
        data = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError("阈值文件不是合法 JSON。") from exc
    if not isinstance(data, dict):
        raise ValueError("阈值文件顶层必须为对象。")
    for key in ("source_split", "encoder_id", "reject_threshold", "accept_threshold"):
        if key not in data:
            raise ValueError(f"阈值文件缺少必需键 {key}。")
    if data.get("source_split") != "cal":
        raise ValueError("阈值文件未标明来源为 cal 校准集。")
    saved_encoder = data.get("encoder_id")
    if not saved_encoder:
        raise ValueError("阈值文件未绑定 encoder_id，拒绝套用到任何编码器（含 local_mock）。")
    if saved_encoder != encoder_id:
        raise ValueError("阈值与当前声纹编码器不匹配，请对当前模型重新校准。")
    raw_reject, raw_accept = data["reject_threshold"], data["accept_threshold"]
    if any(
        isinstance(v, bool) or not isinstance(v, (int, float)) for v in (raw_reject, raw_accept)
    ):
        raise ValueError("阈值必须为数值。")
    reject, accept = float(raw_reject), float(raw_accept)
    _check_thresholds(reject, accept)
    return reject, accept


def _build_pairs_core(
    embeddings: np.ndarray,
    speaker_ids: list[str],
    speaker_roles: list[str],
    *,
    enroll_utts_per_driver: int = 4,
    recording_ids: list[str] | None = None,
    source_sha256s: Sequence[str | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], list[str]]:
    """构造网约车司机核验样本对并返回每对对应的说话人角色，同时按录音与源文件指纹隔离注册/探测池。"""
    for name, seq in (
        ("speaker_ids", speaker_ids), ("speaker_roles", speaker_roles),
        ("recording_ids", recording_ids),
    ):
        if seq is not None and (
            isinstance(seq, (str, bytes)) or not all(isinstance(v, str) for v in seq)
        ):
            raise ValueError(f"{name} 必须为字符串序列。")
    raw_emb = np.asarray(embeddings)
    if raw_emb.dtype.kind not in "fiu":
        raise ValueError("声纹向量必须为实数数组。")
    embeddings = raw_emb.astype(np.float64)
    if embeddings.ndim == 2 and embeddings.shape[1] != 192:
        raise ValueError(f"声纹向量维度必须为 192，收到 {embeddings.shape[1]}。")
    if (
        embeddings.ndim != 2
        or len(embeddings) == 0
        or len(embeddings) != len(speaker_ids)
        or len(speaker_roles) != len(speaker_ids)
        or enroll_utts_per_driver < 1
    ):
        raise ValueError("向量、说话人数量、角色列表或注册条数无效。")
    if recording_ids is not None and len(recording_ids) != len(speaker_ids):
        raise ValueError("每个片段应有对应的原始录音编号。")
    if source_sha256s is not None and len(source_sha256s) != len(speaker_ids):
        raise ValueError("每个片段应有对应的源录音指纹或 None。")
    if not np.isfinite(embeddings).all():
        raise ValueError("声纹向量无效。")
    scales = np.max(np.abs(embeddings), axis=1, keepdims=True)
    if np.any(scales == 0):
        raise ValueError("声纹向量无效。")
    scaled = embeddings / scales
    embeddings = (scaled / np.linalg.norm(scaled, axis=1, keepdims=True)).astype(np.float32)
    by_speaker: dict[str, list[int]] = {}
    role_by_speaker: dict[str, str] = {}
    for idx, (spk, role) in enumerate(zip(speaker_ids, speaker_roles, strict=True)):
        if role not in {"driver", "passenger"} or role_by_speaker.get(spk, role) != role:
            raise ValueError("配对仅支持身份一致的司机和乘客。")
        by_speaker.setdefault(spk, []).append(idx)
        role_by_speaker[spk] = role

    drivers = sorted(s for s, r in role_by_speaker.items() if r == "driver")
    if not drivers:
        raise ValueError("样本集中未包含任何司机（driver），无法构造核验样本对。")
    templates: dict[str, np.ndarray] = {}
    probe_indices_by_spk: dict[str, list[int]] = {}

    # 隔离按目标司机逐个判定：探测片段只因与“目标司机本人”的注册录音/源底音
    # 相同而排除。其他司机注册场次中的乘客片段仍是合法冒充者样本，不得全局
    # 删除，否则同场乘客冒充被系统性剔除、FAR 偏乐观。
    enrolled_by_driver: dict[str, list[int]] = {}
    enrollment_recordings_by_driver: dict[str, set[str]] = {}
    enrollment_sources_by_driver: dict[str, set[str]] = {}
    for drv in drivers:
        idxs = by_speaker[drv]
        if recording_ids:
            enrolled = [i for i in idxs if recording_ids[i] == recording_ids[idxs[0]]][
                :enroll_utts_per_driver
            ]
        else:
            n_enroll = min(enroll_utts_per_driver, max(1, len(idxs) // 4))
            enrolled = idxs[:n_enroll]
        enrolled_by_driver[drv] = enrolled
        enrollment_recordings_by_driver[drv] = (
            {recording_ids[i] for i in enrolled} if recording_ids else set()
        )
        enrollment_sources_by_driver[drv] = (
            {source_sha256s[i] for i in enrolled if source_sha256s[i]}
            if source_sha256s is not None
            else set()
        )

    def _excluded_for_target(idx: int, target_driver: str) -> bool:
        if recording_ids and recording_ids[idx] in enrollment_recordings_by_driver[target_driver]:
            return True
        if source_sha256s is not None:
            src_hash = source_sha256s[idx]
            if src_hash and src_hash in enrollment_sources_by_driver[target_driver]:
                return True
        return False

    enrolled_count = 0
    # 每位司机作为说话人时的基础探测池：本人非注册片段（且与本人注册隔离）；
    # 乘客基础池为全部片段。面向具体目标司机时再按该目标的注册隔离过滤。
    base_probes_by_spk: dict[str, list[int]] = {}
    for drv in drivers:
        idxs = by_speaker[drv]
        enrolled = enrolled_by_driver[drv]
        enrolled_set = set(enrolled)
        probes = [
            i for i in idxs if i not in enrolled_set and not _excluded_for_target(i, drv)
        ]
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
        base_probes_by_spk[drv] = probes

    for spk, role in role_by_speaker.items():
        if role == "passenger":
            base_probes_by_spk[spk] = list(by_speaker[spk])

    # probe_indices_by_spk 保留为基础池（供 meta 计数）；实际配对在下方按目标过滤。
    probe_indices_by_spk = base_probes_by_spk
    enrollment_recordings = set().union(*enrollment_recordings_by_driver.values()) if drivers else set()

    scores: list[float] = []
    labels: list[int] = []
    pair_roles: list[str] = []
    passenger_imposter_pairs = 0
    other_driver_imposter_pairs = 0
    used_probe_indices: set[int] = set()
    pair_probe_indices: list[int] = []

    driver_order = list(templates)
    all_scores = embeddings @ np.stack([templates[d] for d in driver_order]).T
    for drv_pos, drv in enumerate(driver_order):
        # 同人样本对：该司机未参与注册的其余片段
        for idx in probe_indices_by_spk[drv]:
            used_probe_indices.add(idx)
            pair_probe_indices.append(idx)
            scores.append(float(all_scores[idx, drv_pos]))
            labels.append(1)
            pair_roles.append("driver")

        # 异人样本对：同集内乘客语音 + 其他司机语音
        for other_spk, p_idxs in probe_indices_by_spk.items():
            if other_spk == drv:
                continue
            other_role = role_by_speaker[other_spk]
            is_psg = other_role == "passenger"
            for idx in p_idxs:
                if _excluded_for_target(idx, drv):
                    continue
                used_probe_indices.add(idx)
                pair_probe_indices.append(idx)
                scores.append(float(all_scores[idx, drv_pos]))
                labels.append(0)
                pair_roles.append(other_role)
                if is_psg:
                    passenger_imposter_pairs += 1
                else:
                    other_driver_imposter_pairs += 1

    same_pairs = int(sum(labels))
    diff_pairs = int(len(labels) - same_pairs)
    if same_pairs == 0 or diff_pairs == 0:
        raise ValueError("缺少有效的同人或异人核验样本对（需同时含司机探测段与异人语音）。")

    meta = {
        "drivers_count": len(drivers),
        "enrollment_segments": enrolled_count,
        "enrollment_recordings": len(enrollment_recordings),
        "probe_segments": len(used_probe_indices),
        "same_pairs": same_pairs,
        "diff_pairs": diff_pairs,
        "passenger_imposter_pairs": passenger_imposter_pairs,
        "other_driver_imposter_pairs": other_driver_imposter_pairs,
    }
    return (
        np.asarray(scores, dtype=np.float32),
        np.asarray(labels, dtype=np.int32),
        meta,
        pair_roles,
        pair_probe_indices,
    )


def build_driver_verification_pairs_with_roles(
    embeddings: np.ndarray,
    speaker_ids: list[str],
    speaker_roles: list[str],
    *,
    enroll_utts_per_driver: int = 4,
    recording_ids: list[str] | None = None,
    source_sha256s: Sequence[str | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], list[str]]:
    """构造核验样本对并返回每对的冒充者/同人角色（见 _build_pairs_core 隔离规则）。"""
    scores, labels, meta, pair_roles, _ = _build_pairs_core(
        embeddings,
        speaker_ids,
        speaker_roles,
        enroll_utts_per_driver=enroll_utts_per_driver,
        recording_ids=recording_ids,
        source_sha256s=source_sha256s,
    )
    return scores, labels, meta, pair_roles


def build_driver_verification_pairs_detailed(
    embeddings: np.ndarray,
    speaker_ids: list[str],
    speaker_roles: list[str],
    *,
    enroll_utts_per_driver: int = 4,
    recording_ids: list[str] | None = None,
    source_sha256s: Sequence[str | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], list[str], list[int]]:
    """同上，并返回每对探测片段在输入数组中的下标，供过滤后条件指标计算。"""
    return _build_pairs_core(
        embeddings,
        speaker_ids,
        speaker_roles,
        enroll_utts_per_driver=enroll_utts_per_driver,
        recording_ids=recording_ids,
        source_sha256s=source_sha256s,
    )


def build_driver_verification_pairs(
    embeddings: np.ndarray,
    speaker_ids: list[str],
    speaker_roles: list[str],
    *,
    enroll_utts_per_driver: int = 4,
    recording_ids: list[str] | None = None,
    source_sha256s: Sequence[str | None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """构造网约车司机核验样本对（司机注册模板 vs 同司机其余片段 / 乘客与异司机片段）。

    注意：用于构建注册模板的片段及其同录音/同源副本严格排除在评测探测集之外，杜绝泄漏。
    """
    scores, labels, meta, _ = build_driver_verification_pairs_with_roles(
        embeddings,
        speaker_ids,
        speaker_roles,
        enroll_utts_per_driver=enroll_utts_per_driver,
        recording_ids=recording_ids,
        source_sha256s=source_sha256s,
    )
    return scores, labels, meta
