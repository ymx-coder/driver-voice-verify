"""零权重独立核验 120 段多事件车厢混合录音的冻结清单与逐单账本（供 CI 执行）。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "mixed_trips_120_manifest.json"
SEGMENTS = ROOT / "data" / "segments.jsonl"
CAL_FILE = ROOT / "checkpoints" / "calibration_thresholds.json"
LEDGER = ROOT / "reports" / "mixed-trips-120" / "ledger.json"
METRICS = ROOT / "reports" / "mixed-trips-120" / "metrics.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def verify() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    cal = json.loads(CAL_FILE.read_text(encoding="utf-8"))

    segs = {
        row["segment_id"]: row
        for line in SEGMENTS.read_text(encoding="utf-8").splitlines()
        if line.strip()
        for row in [json.loads(line)]
    }

    manifest_sha = _sha256(MANIFEST)
    ledger_sha = _sha256(LEDGER)
    _req(metrics["manifest_sha256"] == manifest_sha, "manifest SHA-256 与 metrics 不一致")
    _req(ledger["manifest_sha256"] == manifest_sha, "manifest SHA-256 与 ledger 不一致")
    _req(metrics["ledger_sha256"] == ledger_sha, "ledger SHA-256 与 metrics 不一致")

    # 1) 校验注册片段与行程事件零泄漏且全部来自 test 划分
    enrolled_recs: set[str] = set()
    enrolled_shas: set[str] = set()
    for drv_id, items in manifest["enrollment_by_driver"].items():
        _req(len(items) == 4, f"司机 {drv_id} 注册片段数非 4")
        for item in items:
            s = segs[item["segment_id"]]
            _req(s["split"] == "test" and s["speaker_id"] == drv_id, f"注册片段非法: {item}")
            enrolled_recs.add(item["recording_id"])
            if item.get("source_sha256"):
                enrolled_shas.add(item["source_sha256"])

    trips = manifest["trips"]
    _req(len(trips) == 120, f"行程数应为 120，实际 {len(trips)}")
    pos_manifest = [t for t in trips if t["trip_type"] == "target_driver_present"]
    neg_manifest = [t for t in trips if t["trip_type"] == "imposter_only"]
    _req(len(pos_manifest) == 100 and len(neg_manifest) == 20, "正负行程划分应为 100/20")

    pos_driver_segs: set[str] = set()
    for t in trips:
        _req(len(t["ground_truth_intervals"]) == 4, f"行程事件数非 4: {t['trip_id']}")
        for ev in t["ground_truth_intervals"]:
            s = segs[ev["segment_id"]]
            _req(s["split"] == "test", f"事件不属于 test 划分: {ev['segment_id']}")
            _req(ev["recording_id"] not in enrolled_recs, f"存在注册录音泄漏: {ev}")
            _req(ev["source_sha256"] not in enrolled_shas, f"存在注册源指纹泄漏: {ev}")
            if t["trip_type"] == "target_driver_present" and ev["event_role"] == "target_driver":
                _req(ev["speaker_id"] == t["target_driver_id"], "正例目标司机不一致")
                pos_driver_segs.add(ev["segment_id"])
            if t["trip_type"] == "imposter_only":
                _req(ev["speaker_id"] != t["target_driver_id"], "负例行程混入目标司机")
    _req(len(pos_driver_segs) == 100, f"100 条正例司机片段应互不重复，实际 {len(pos_driver_segs)}")

    # 2) 校验账本模型、阈值与逐单重算计数完全一致
    rt = metrics["runtime"]
    _req(rt["vad_mode"] == "silero_onnx" and rt["campp_mode"] == "campp_onnx", "非预训练 ONNX")
    _req(
        rt["reject_threshold"] == cal["reject_threshold"]
        and rt["accept_threshold"] == cal["accept_threshold"],
        "阈值与 checkpoints/calibration_thresholds.json 不一致",
    )

    rows = ledger["trips"]
    _req(len(rows) == 120, f"ledger 行程数应为 120，实际 {len(rows)}")
    _req([r["trip_id"] for r in rows] == [t["trip_id"] for t in trips], "trip_id 序列不一致")
    _req(all(r["vad_mode"] == "silero_onnx" and r["campp_mode"] == "campp_onnx" for r in rows), "存在降级记录")

    pos_rows = [r for r in rows if r["trip_type"] == "target_driver_present"]
    neg_rows = [r for r in rows if r["trip_type"] == "imposter_only"]
    pos_hits = sum(1 for r in pos_rows if r["driver_hit"])
    neg_fp = sum(1 for r in neg_rows if r["overall_decision"] == "ACCEPT_MATCH")
    all_ev = [ev for r in rows for ev in r["event_outcomes"]]
    nat_ev = [ev for ev in all_ev if ev["speaker_role"] != "nav_tts"]
    nav_ev = [ev for ev in all_ev if ev["speaker_role"] == "nav_tts"]

    _req(pos_hits == metrics["positive_trips_100"]["driver_hit_trips"], "正例命中数不一致")
    _req(
        pos_hits == metrics["positive_trips_100"]["core_eval_cross_check_driver_hit_trips"],
        "正例命中数与核心评测交叉核对不一致",
    )
    _req(neg_fp == metrics["imposter_only_trips_20"]["false_match_trips"], "负例误匹配数不一致")
    _req(
        neg_fp == metrics["imposter_only_trips_20"]["core_eval_cross_check_any_match_trips"],
        "负例误匹配数与核心评测交叉核对不一致",
    )
    _req(
        sum(1 for ev in all_ev if ev["detected"]) == metrics["all_480_events"]["vad_detected"],
        "VAD 检出数不一致",
    )
    _req(
        sum(1 for ev in nat_ev if ev["passed_filter"])
        == metrics["all_480_events"]["natural_passed_filter"],
        "自然语音通过数不一致",
    )
    _req(
        sum(1 for ev in nav_ev if not ev["passed_filter"])
        == metrics["all_480_events"]["navigation_blocked"],
        "导航拦截数不一致",
    )

    print(
        f"PASS mixed-trips-120 | pos_hit={pos_hits}/100 ({metrics['positive_trips_100']['driver_hit_rate_pct']}%) "
        f"| imposter_fp={neg_fp}/20 ({metrics['imposter_only_trips_20']['false_match_rate_pct']}%) "
        f"| vad={metrics['all_480_events']['vad_detected']}/480 "
        f"| nav_block={metrics['all_480_events']['navigation_blocked']}/{len(nav_ev)} "
        f"| manifest={manifest_sha[:12]}"
    )


if __name__ == "__main__":
    try:
        verify()
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
