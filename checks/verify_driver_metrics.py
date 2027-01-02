"""零权重核对 driver-voice-verify 全部已发布评测账本与唯一 EER 口径（供 CI 执行）。"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOICE_METRICS = ROOT / "reports" / "voice-19d1dc8" / "metrics.json"
ASYNC_METRICS = ROOT / "reports" / "async-recordings" / "metrics.json"
MIXED_120_METRICS = ROOT / "reports" / "mixed-trips-120" / "metrics.json"
CAL_THRESHOLDS = ROOT / "checkpoints" / "calibration_thresholds.json"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def verify() -> None:
    voice = json.loads(VOICE_METRICS.read_text(encoding="utf-8"))
    async_data = json.loads(ASYNC_METRICS.read_text(encoding="utf-8"))
    mixed = json.loads(MIXED_120_METRICS.read_text(encoding="utf-8"))
    cal = json.loads(CAL_THRESHOLDS.read_text(encoding="utf-8"))

    # 1) 片段级播报过滤与唯一 EER 口径（test split，CAM++ ONNX，5,202 标注自然语音对）
    flt = voice["broadcast_filter_test"]
    cm = flt["confusion_matrix"]
    _req(flt["test_segments_total"] == 1000, "测试集片段总数应为 1000")
    _req(cm["tp"] == 585 and cm["tp"] + cm["fn"] == 614, "自然对话召回分子/分母不符")
    _req(cm["tn"] == 386 and cm["tn"] + cm["fp"] == 386, "导航过滤分子/分母不符")

    tsv = voice["test_speaker_verification"]
    ps = tsv["pair_stats"]
    cal_op = tsv["applied_calibrated_thresholds"]
    _req(ps["same_pairs"] == 306 and ps["diff_pairs"] == 4896, "测试集配对数应为 306/4896")
    _req(cal_op["reject_threshold"] == cal["reject_threshold"], "下界阈值与校准文件不一致")
    _req(cal_op["accept_threshold"] == cal["accept_threshold"], "上界阈值与校准文件不一致")
    _req(cal_op["false_accepts"] == 2 and cal_op["false_rejects"] == 0, "校准阈值误通过/自动误拒不符")
    same_direct = ps["same_pairs"] - round(ps["same_pairs"] * cal_op["frr_at_accept_pct"] / 100.0)
    _req(same_direct == 302, f"同人直接通过数应为 302，实际 {same_direct}")
    # 唯一对外 EER 口径：测试集真值自然语音样本对单阈值 EER（scripts/run_eval.py -> calibrator.compute_eer）
    canonical_eer = tsv["eer_pct"]
    _req(abs(canonical_eer - 0.49) < 1e-6, f"唯一 EER 口径应为 0.49%，实际 {canonical_eer}")

    # 2) 120 段端到端多事件模拟录音
    _req(mixed["positive_trips_100"]["total"] == 100, "正例行程数应为 100")
    _req(mixed["imposter_only_trips_20"]["total"] == 20, "冒充负例行程数应为 20")
    _req(mixed["all_480_events"]["total_events"] == 480, "总事件数应为 480")

    # 3) 异步核验 MySQL + Redis + RabbitMQ 吞吐账本与决策校验和一致
    runs = async_data["runs"]
    base_rps = statistics.median(r["recordings_per_second"] for r in runs["base"])
    opt_key = "worker2_hotpath" if "worker2_hotpath" in runs else "worker2"
    opt_rps = statistics.median(r["recordings_per_second"] for r in runs[opt_key])
    checksums = {
        r["decision_checksum"]
        for group in runs.values()
        for r in group
        if isinstance(r, dict) and "decision_checksum" in r
    }
    _req(len(checksums) == 1, f"异步实测各轮 decision_checksum 不一致: {checksums}")
    _req(opt_rps > base_rps, f"优化后吞吐未高于基线: {opt_rps} <= {base_rps}")

    print(
        f"PASS driver-metrics | filter=585/614,386/386 | pairs=2/4896,302/306 "
        f"| canonical_test_eer={canonical_eer}% "
        f"| trips120=pos:{mixed['positive_trips_100']['driver_hit_trips']}/100,"
        f"neg_fp:{mixed['imposter_only_trips_20']['false_match_trips']}/20 "
        f"| async_rps={base_rps:.2f}->{opt_rps:.2f} ({opt_key})"
    )


if __name__ == "__main__":
    try:
        verify()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
