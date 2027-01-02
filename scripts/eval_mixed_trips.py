"""构建并冻结 120 段真实多事件车厢混合录音（100 正例行程 + 20 冒充负例行程），
随后使用冻结的 Silero VAD + TinyAudioCNN + CAM++ ONNX 与校准双阈值执行端到端实测并输出逐单账本。

防泄漏纪律：
1. 全部音频片段严格取自 test 划分（AISHELL-1 9 名测试司机、9 名测试乘客、3 种测试导航音色 51 份独立底音）；
2. 每名测试司机仅用首组会话 S01（4 段）注册模板，120 段行程全部只使用 S02..S10 非注册探测片段，
   且按 segment_id、recording_id、source_sha256 三重校验零交叠；
3. 100 条正例行程使用 100 条互不重复的测试司机探测片段与 100 条互不重复的测试乘客片段，
   每条行程 4 个事件随机打乱顺序并叠加 10–16 dB 车厢底噪；
4. 20 条负例行程不含目标司机（含 1 名其他测试司机 + 1 名乘客 + 2 段导航播报），检验冒充者是否误触发命中；
5. 本脚本不训练任何模型、不调整任何阈值，直接运行已冻结的校准阈值 [0.4169, 0.6369)。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_DIR))

from driver_voice_verify.adapters import (  # noqa: E402
    MockReviewLLMClient,
    create_campp_adapter,
    create_vad_adapter,
)
from driver_voice_verify.config import get_settings  # noqa: E402
from driver_voice_verify.data.corpus import load_dataset  # noqa: E402
from driver_voice_verify.evaluation.recordings import (  # noqa: E402
    _union_length,
    enroll_test_drivers,
    eval_end_to_end_vad_trips,
)
from driver_voice_verify.verification import (  # noqa: E402
    DriverVoiceVerificationPipeline,
    VoiceTemplateStore,
)
from fetch_public_audio import (  # noqa: E402
    SAMPLE_RATE,
    _apply_cabin_acoustics,
    _decode_to_16k_float32,
    _generate_cabin_noise,
    _sha256_file,
    _trim_or_pad_speech,
    _write_wav_16k,
)

MANIFEST_DEFAULT = PROJECT_ROOT / "data" / "mixed_trips_120_manifest.json"
DEFAULT_OUT_DIR = PROJECT_ROOT / "reports" / "mixed-trips-120"
DEFAULT_SEED = 20270102
POSITIVE_TRIPS = 100
IMPOSTER_TRIPS = 20
TRIP_DURATION_SEC = 16
EVENT_SLOTS = ((0.6, 3.0), (4.3, 6.7), (8.0, 10.4), (11.7, 14.1))


def _wilson_ci(successes: int, total: int) -> list[float] | None:
    if total <= 0:
        return None
    p = successes / total
    z = 1.95996398454
    denom = 1.0 + z * z / total
    center = p + z * z / (2.0 * total)
    radius = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    return [
        round(100.0 * (center - radius) / denom, 2),
        round(100.0 * (center + radius) / denom, 2),
    ]


def _git_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else None


def _resolve_raw_source_map(
    raw_root: Path,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """建立 source_sha256 -> 原始音频文件路径的确定性映射，避免依赖文件名猜测。"""
    aishell_map: dict[str, Path] = {}
    nav_map: dict[str, Path] = {}
    aishell_dir = raw_root / "aishell1"
    nav_dir = raw_root / "nav_tts"
    if not aishell_dir.is_dir() or not nav_dir.is_dir():
        raise FileNotFoundError(
            f"原始公开语料缓存缺失：需要 {aishell_dir} 与 {nav_dir}（先运行 fetch_public_audio.py）。"
        )
    for wav in sorted(aishell_dir.rglob("*.wav")):
        aishell_map[_sha256_file(wav)] = wav
    for mp3 in sorted(nav_dir.rglob("*.mp3")):
        nav_map[_sha256_file(mp3)] = mp3
    return aishell_map, nav_map


def build_frozen_manifest(
    *,
    raw_root: Path,
    wav_dir: Path,
    manifest_path: Path,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """构建 120 段混合录音 WAV 并写出冻结清单（含每条 WAV 哈希与每事件源指纹）。"""
    segments, _ = load_dataset(PROJECT_ROOT / "data")
    test_segs = [s for s in segments if s.split == "test"]
    aishell_by_sha, nav_by_sha = _resolve_raw_source_map(raw_root)

    # 严格识别每名测试司机的首组注册录音 S01，全部从探测池剔除
    enrollment_by_driver: dict[str, list[dict[str, Any]]] = {}
    driver_probes: dict[str, list[Any]] = {}
    passengers: list[Any] = []
    nav_by_source: dict[str, Any] = {}

    by_drv_rec: dict[str, dict[str, list[Any]]] = {}
    for seg in test_segs:
        if seg.speaker_role == "driver":
            by_drv_rec.setdefault(seg.speaker_id, {}).setdefault(seg.recording_id, []).append(seg)
        elif seg.speaker_role == "passenger":
            passengers.append(seg)
        elif seg.speaker_role == "nav_tts":
            src_sha = getattr(seg, "source_sha256", None)
            if src_sha and src_sha not in nav_by_source:
                nav_by_source[src_sha] = seg

    enrolled_rec_ids: set[str] = set()
    enrolled_source_shas: set[str] = set()
    for drv_id in sorted(by_drv_rec):
        recs = sorted(by_drv_rec[drv_id].items())
        first_rec, first_segs = recs[0]
        enrolled_rec_ids.add(first_rec)
        enrollment_by_driver[drv_id] = [
            {
                "segment_id": s.segment_id,
                "recording_id": s.recording_id,
                "source_sha256": getattr(s, "source_sha256", None),
            }
            for s in first_segs[:4]
        ]
        for s in first_segs:
            src_sha = s.source_sha256
            if src_sha:
                enrolled_source_shas.add(str(src_sha))
        probes = [
            s
            for rec_id, rec_segs in recs[1:]
            for s in rec_segs
            if rec_id not in enrolled_rec_ids
            and getattr(s, "source_sha256", None) not in enrolled_source_shas
        ]
        driver_probes[drv_id] = probes

    driver_ids = sorted(driver_probes)
    nav_unique_segs = [nav_by_source[k] for k in sorted(nav_by_source)]
    if len(driver_ids) != 9 or len(passengers) < POSITIVE_TRIPS + IMPOSTER_TRIPS:
        raise RuntimeError(
            f"测试集样本规模不足：drivers={len(driver_ids)}, passengers={len(passengers)}"
        )

    decoded_cache: dict[Path, np.ndarray] = {}

    def _get_pcm(seg: Any) -> np.ndarray:
        sha = str(seg.source_sha256)
        path = nav_by_sha.get(sha) if seg.speaker_role == "nav_tts" else aishell_by_sha.get(sha)
        if path is None:
            raise FileNotFoundError(f"找不到片段 {seg.segment_id} 的源音频 sha={sha}")
        pcm = decoded_cache.get(path)
        if pcm is None:
            pcm = _decode_to_16k_float32(path)
            decoded_cache[path] = pcm
        return pcm

    rng = np.random.default_rng(seed)
    wav_dir.mkdir(parents=True, exist_ok=True)
    # 每位司机按循环指针分配互不重复的探测片段
    drv_cursor = {d: 0 for d in driver_ids}
    trips: list[dict[str, Any]] = []

    def _next_driver_probe(drv_id: str) -> Any:
        pool = driver_probes[drv_id]
        idx = drv_cursor[drv_id]
        if idx >= len(pool):
            raise RuntimeError(f"司机 {drv_id} 非注册探测片段已耗尽（{len(pool)}）")
        drv_cursor[drv_id] = idx + 1
        return pool[idx]

    def _synthesize_trip(
        *,
        trip_id: str,
        trip_type: str,
        target_driver_id: str,
        event_segs: list[tuple[str, Any]],
    ) -> dict[str, Any]:
        # 随机打乱 4 个事件在 16 秒中的顺序，杜绝固定位置偏置
        perm = rng.permutation(len(EVENT_SLOTS))
        ordered_events = [event_segs[int(i)] for i in perm]
        trip_len = TRIP_DURATION_SEC * SAMPLE_RATE
        snr_db = float(rng.uniform(10.0, 16.0))
        trip_wav = _generate_cabin_noise(trip_len, rng) * (0.16 / (10.0 ** (snr_db / 20.0)))

        gt_intervals: list[dict[str, Any]] = []
        for (s_sec, e_sec), (role_label, seg) in zip(EVENT_SLOTS, ordered_events, strict=True):
            seg_len = int(round((e_sec - s_sec) * SAMPLE_RATE))
            seg_clean = _trim_or_pad_speech(_get_pcm(seg), seg_len, rng)
            processed = _apply_cabin_acoustics(
                seg_clean,
                role=seg.speaker_role,
                snr_db=28.0,
                hard_case=False,
                rng=rng,
            )
            left = int(round(s_sec * SAMPLE_RATE))
            trip_wav[left : left + seg_len] += processed
            gt_intervals.append(
                {
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "segment_id": seg.segment_id,
                    "recording_id": seg.recording_id,
                    "source_sha256": getattr(seg, "source_sha256", None),
                    "speaker_id": seg.speaker_id,
                    "speaker_role": seg.speaker_role,
                    "event_role": role_label,
                    "is_natural_speech": int(seg.speaker_role != "nav_tts"),
                }
            )
        peak = max(float(np.max(np.abs(trip_wav))), 1e-5)
        if peak > 0.95:
            trip_wav = trip_wav * (0.95 / peak)
        rel_name = f"{trip_id.lower().replace('-', '_')}.wav"
        wav_path = wav_dir / rel_name
        wav_sha = _write_wav_16k(wav_path, trip_wav)
        return {
            "trip_id": trip_id,
            "trip_type": trip_type,
            "target_driver_id": target_driver_id,
            "wav_filename": rel_name,
            "wav_sha256": wav_sha,
            "snr_db": round(snr_db, 3),
            "duration_sec": float(TRIP_DURATION_SEC),
            "ground_truth_intervals": gt_intervals,
        }

    # 1) 100 条目标司机正例行程：1 目标司机 + 1 乘客 + 2 导航播报
    for idx in range(POSITIVE_TRIPS):
        drv_id = driver_ids[idx % len(driver_ids)]
        drv_seg = _next_driver_probe(drv_id)
        psg_seg = passengers[idx]
        nav1 = nav_unique_segs[(idx * 2) % len(nav_unique_segs)]
        nav2 = nav_unique_segs[(idx * 2 + 1) % len(nav_unique_segs)]
        trips.append(
            _synthesize_trip(
                trip_id=f"MTRIP-{idx + 1:03d}",
                trip_type="target_driver_present",
                target_driver_id=drv_id,
                event_segs=[
                    ("target_driver", drv_seg),
                    ("passenger", psg_seg),
                    ("nav_tts", nav1),
                    ("nav_tts", nav2),
                ],
            )
        )

    # 2) 20 条冒充者负例行程（无目标司机）：1 其他测试司机 + 1 乘客 + 2 导航播报
    for idx in range(IMPOSTER_TRIPS):
        target_id = driver_ids[idx % len(driver_ids)]
        other_id = driver_ids[(idx + 1 + (idx // len(driver_ids))) % len(driver_ids)]
        assert other_id != target_id
        other_seg = _next_driver_probe(other_id)
        psg_seg = passengers[POSITIVE_TRIPS + idx]
        nav1 = nav_unique_segs[((POSITIVE_TRIPS + idx) * 2) % len(nav_unique_segs)]
        nav2 = nav_unique_segs[((POSITIVE_TRIPS + idx) * 2 + 1) % len(nav_unique_segs)]
        trips.append(
            _synthesize_trip(
                trip_id=f"MTRIP-{POSITIVE_TRIPS + idx + 1:03d}",
                trip_type="imposter_only",
                target_driver_id=target_id,
                event_segs=[
                    ("other_driver", other_seg),
                    ("passenger", psg_seg),
                    ("nav_tts", nav1),
                    ("nav_tts", nav2),
                ],
            )
        )

    # 严格交叉核验零泄漏
    all_probe_segs = [e["segment_id"] for t in trips for e in t["ground_truth_intervals"]]
    all_probe_recs = {e["recording_id"] for t in trips for e in t["ground_truth_intervals"]}
    all_probe_shas = {e["source_sha256"] for t in trips for e in t["ground_truth_intervals"]}
    if all_probe_recs & enrolled_rec_ids or all_probe_shas & enrolled_source_shas:
        raise RuntimeError("检测到注册集与行程探测集存在录音或源指纹交叠！")
    pos_driver_segs = [
        e["segment_id"]
        for t in trips
        if t["trip_type"] == "target_driver_present"
        for e in t["ground_truth_intervals"]
        if e["event_role"] == "target_driver"
    ]
    if len(set(pos_driver_segs)) != POSITIVE_TRIPS:
        raise RuntimeError("100 条正例行程的目标司机探测片段存在重复！")

    manifest = {
        "schema_version": "mixed_trips_120_v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "positive_trips": POSITIVE_TRIPS,
        "imposter_trips": IMPOSTER_TRIPS,
        "total_trips": len(trips),
        "total_events": len(all_probe_segs),
        "distinct_positive_driver_segments": len(set(pos_driver_segs)),
        "distinct_passenger_segments": len(
            {
                e["segment_id"]
                for t in trips
                for e in t["ground_truth_intervals"]
                if e["speaker_role"] == "passenger"
            }
        ),
        "distinct_navigation_sources": len(
            {
                e["source_sha256"]
                for t in trips
                for e in t["ground_truth_intervals"]
                if e["speaker_role"] == "nav_tts"
            }
        ),
        "enrollment_by_driver": enrollment_by_driver,
        "trips": trips,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"BUILT manifest={manifest_path} sha256={_sha256_file(manifest_path)} "
        f"trips={len(trips)} (pos={POSITIVE_TRIPS}, imposter={IMPOSTER_TRIPS})"
    )
    return manifest


def _attribute_single_trip(
    trip: dict[str, Any],
    rec_result: Any,
    elapsed_ms: float,
) -> dict[str, Any]:
    """记录单条行程的逐窗口原始输出与两阶段并集事件归因，供独立零权重账本复核。"""
    target_driver = trip["target_driver_id"]
    gt_events = trip["ground_truth_intervals"]
    seg_records = [
        {
            "start_sec": round(float(s.start_sec), 4),
            "end_sec": round(float(s.end_sec), 4),
            "natural_speech_prob": round(float(s.natural_speech_prob), 4),
            "passed_broadcast_filter": bool(s.passed_broadcast_filter),
            "cosine_similarity": (
                round(float(s.cosine_similarity), 6) if s.cosine_similarity is not None else None
            ),
            "decision": s.decision,
            "latency_ms": float(s.latency_ms),
        }
        for s in rec_result.segments
    ]

    # 按 recordings.py 相同并集归因规则把窗口归因至唯一最大交叠事件
    assigned: dict[int, list[dict[str, Any]]] = {idx: [] for idx in range(len(gt_events))}
    unattributed_accepts = 0
    for s in seg_records:
        s_len = max(s["end_sec"] - s["start_sec"], 1e-6)
        overlaps: list[tuple[float, int]] = []
        for idx, ev in enumerate(gt_events):
            ov = max(0.0, min(s["end_sec"], ev["end_sec"]) - max(s["start_sec"], ev["start_sec"]))
            if ov > 0.0:
                overlaps.append((ov, idx))
        if not overlaps:
            if s["decision"] == "ACCEPT_MATCH":
                unattributed_accepts += 1
            continue
        overlaps.sort(key=lambda item: item[0], reverse=True)
        best_ov, best_idx = overlaps[0]
        if best_ov / s_len <= 0.50:
            if s["decision"] == "ACCEPT_MATCH":
                unattributed_accepts += 1
            continue
        assigned[best_idx].append(s)

    event_outcomes: list[dict[str, Any]] = []
    driver_hit = False
    imposter_false_accept = False
    passenger_accept = False
    other_driver_accept = False
    nav_accept = False

    for idx, ev in enumerate(gt_events):
        ev_len = max(ev["end_sec"] - ev["start_sec"], 1e-6)
        segs = assigned[idx]
        clipped = [
            (max(s["start_sec"], ev["start_sec"]), min(s["end_sec"], ev["end_sec"])) for s in segs
        ]
        coverage = _union_length(clipped) / ev_len
        detected = coverage >= 0.45
        passed_segs = [s for s in segs if s["passed_broadcast_filter"]]
        passed = detected and bool(passed_segs)
        decisions = [s["decision"] for s in passed_segs]
        accepted = any(d == "ACCEPT_MATCH" for d in decisions)
        reviewed = (not accepted) and any(d == "MANUAL_REVIEW" for d in decisions)
        rejected = (not accepted) and (not reviewed) and any(d == "REJECT_MISMATCH" for d in decisions)

        if ev["speaker_role"] == "driver" and ev["speaker_id"] == target_driver and accepted:
            driver_hit = True
        if ev["speaker_role"] == "passenger" and accepted:
            passenger_accept = True
            imposter_false_accept = True
        if ev["speaker_role"] == "driver" and ev["speaker_id"] != target_driver and accepted:
            other_driver_accept = True
            imposter_false_accept = True
        if ev["speaker_role"] == "nav_tts" and accepted:
            nav_accept = True
            imposter_false_accept = True

        event_outcomes.append(
            {
                "segment_id": ev["segment_id"],
                "speaker_id": ev["speaker_id"],
                "speaker_role": ev["speaker_role"],
                "event_role": ev["event_role"],
                "start_sec": ev["start_sec"],
                "end_sec": ev["end_sec"],
                "coverage": round(coverage, 4),
                "detected": detected,
                "passed_filter": passed,
                "accepted": accepted,
                "reviewed": reviewed,
                "rejected": rejected,
            }
        )

    return {
        "trip_id": trip["trip_id"],
        "trip_type": trip["trip_type"],
        "target_driver_id": target_driver,
        "wav_filename": trip["wav_filename"],
        "wav_sha256": trip["wav_sha256"],
        "snr_db": trip["snr_db"],
        "vad_mode": rec_result.vad_mode,
        "campp_mode": rec_result.campp_mode,
        "overall_decision": rec_result.overall_decision,
        "elapsed_ms": round(elapsed_ms, 3),
        "vad_segments_count": rec_result.vad_segments_count,
        "passed_filter_count": rec_result.passed_filter_count,
        "filtered_out_count": rec_result.filtered_out_count,
        "driver_hit": driver_hit,
        "imposter_false_accept": imposter_false_accept,
        "passenger_accept": passenger_accept,
        "other_driver_accept": other_driver_accept,
        "nav_accept": nav_accept,
        "unattributed_accepts": unattributed_accepts,
        "segments": seg_records,
        "event_outcomes": event_outcomes,
    }


def evaluate_frozen_manifest(
    *,
    wav_dir: Path,
    manifest_path: Path,
    output_dir: Path,
    audio_root: Path,
    threads: int = 2,
    threshold_mode: str = "calibrated",
) -> dict[str, Any]:
    """加载冻结清单，强制使用预训练 ONNX 与校准阈值跑完 120 段录音并输出账本。"""
    if threshold_mode not in {"calibrated", "fixed"}:
        raise ValueError("threshold_mode 必须为 calibrated 或 fixed")
    torch.set_num_threads(threads)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = _sha256_file(manifest_path)

    # 校验全部 120 份 WAV 存在且 SHA-256 与冻结清单一致
    trips_for_eval: list[dict[str, Any]] = []
    for item in manifest["trips"]:
        wav_path = (wav_dir / item["wav_filename"]).resolve()
        if not wav_path.is_file():
            raise FileNotFoundError(f"缺少行程音频: {wav_path}")
        actual_sha = _sha256_file(wav_path)
        if actual_sha != item["wav_sha256"]:
            raise ValueError(
                f"音频 {item['trip_id']} 哈希与冻结清单不一致：{actual_sha} != {item['wav_sha256']}"
            )
        trips_for_eval.append({**item, "path": wav_path})

    settings = get_settings()
    settings.threshold_mode = threshold_mode
    vad = create_vad_adapter(settings)
    campp = create_campp_adapter(settings)
    if vad.mode != "silero_onnx" or campp.mode != "campp_onnx":
        raise RuntimeError(f"严格预训练模式失败：vad={vad.mode}, campp={campp.mode}")

    segments, features = load_dataset(settings.data_dir)
    started = datetime.now(UTC)
    with tempfile.TemporaryDirectory(prefix="mixed120_") as tmp:
        store = VoiceTemplateStore(Path(tmp) / "mixed120.sqlite3")
        pipe = DriverVoiceVerificationPipeline(
            settings=settings,
            vad_adapter=vad,
            campp_adapter=campp,
            review_llm=MockReviewLLMClient(),
            store=store,
            use_calibrated_thresholds=(threshold_mode == "calibrated"),
        )
        # 严格只用 S01 注册 9 名测试司机
        enrolled = enroll_test_drivers(
            pipe,
            {"benchmark_3s_wavs": [], "mixed_vad_eval_trips": trips_for_eval},
            segments,
            features,
            audio_root=audio_root,
        )
        # 核对实际注册片段与冻结清单完全一致
        for drv_id, seg_ids in enrolled.items():
            expected_ids = [e["segment_id"] for e in manifest["enrollment_by_driver"][drv_id]]
            if seg_ids != expected_ids:
                raise RuntimeError(
                    f"司机 {drv_id} 注册片段与冻结清单不一致: {seg_ids} != {expected_ids}"
                )

        # 预热 2 次不计入延迟统计
        for warm in trips_for_eval[:2]:
            pipe.verify_recording_bytes(
                driver_id=warm["target_driver_id"],
                raw_bytes=warm["path"].read_bytes(),
                filename=warm["wav_filename"],
                create_review_ticket=False,
            )

        ledger_rows: list[dict[str, Any]] = []
        latencies_ms: list[float] = []
        t_all = time.perf_counter()
        for trip in trips_for_eval:
            raw = trip["path"].read_bytes()
            t0 = time.perf_counter()
            rec = pipe.verify_recording_bytes(
                driver_id=trip["target_driver_id"],
                raw_bytes=raw,
                filename=trip["wav_filename"],
                create_review_ticket=False,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if rec.vad_mode != "silero_onnx" or rec.campp_mode != "campp_onnx":
                raise RuntimeError(f"运行期间发生模型降级：{trip['trip_id']}")
            latencies_ms.append(dt_ms)
            ledger_rows.append(_attribute_single_trip(trip, rec, dt_ms))
        wall_sec = time.perf_counter() - t_all

        # 同时使用核心 evaluation/recordings.py::eval_end_to_end_vad_trips 做交叉核对
        pos_trips = [t for t in trips_for_eval if t["trip_type"] == "target_driver_present"]
        neg_trips = [t for t in trips_for_eval if t["trip_type"] == "imposter_only"]
        core_pos = eval_end_to_end_vad_trips(pipe, pos_trips)
        core_neg = eval_end_to_end_vad_trips(pipe, neg_trips)

    pos_rows = [r for r in ledger_rows if r["trip_type"] == "target_driver_present"]
    neg_rows = [r for r in ledger_rows if r["trip_type"] == "imposter_only"]

    pos_driver_hit = sum(1 for r in pos_rows if r["driver_hit"])
    pos_any_match = sum(1 for r in pos_rows if r["overall_decision"] == "ACCEPT_MATCH")
    pos_imposter_accept = sum(1 for r in pos_rows if r["imposter_false_accept"])
    neg_false_match = sum(1 for r in neg_rows if r["overall_decision"] == "ACCEPT_MATCH")
    neg_clean_block = len(neg_rows) - neg_false_match

    all_events = [ev for r in ledger_rows for ev in r["event_outcomes"]]
    nat_events = [ev for ev in all_events if ev["speaker_role"] != "nav_tts"]
    nav_events = [ev for ev in all_events if ev["speaker_role"] == "nav_tts"]
    drv_target_events = [ev for ev in all_events if ev["event_role"] == "target_driver"]
    other_drv_events = [ev for ev in all_events if ev["event_role"] == "other_driver"]
    psg_events = [ev for ev in all_events if ev["speaker_role"] == "passenger"]

    detected_events = sum(1 for ev in all_events if ev["detected"])
    nat_passed = sum(1 for ev in nat_events if ev["passed_filter"])
    nav_blocked = sum(1 for ev in nav_events if not ev["passed_filter"])
    nav_missed_vad = sum(1 for ev in nav_events if not ev["detected"])
    nav_filtered_model = sum(1 for ev in nav_events if ev["detected"] and not ev["passed_filter"])

    lat_sorted = sorted(latencies_ms)
    metrics: dict[str, Any] = {
        "schema_version": "mixed_trips_120_eval_v1",
        "evaluated_at_utc": started.isoformat(),
        "git_commit": _git_commit(),
        "manifest_path": manifest_path.relative_to(PROJECT_ROOT).as_posix(),
        "manifest_sha256": manifest_sha,
        "runtime": {
            "vad_mode": vad.mode,
            "campp_mode": campp.mode,
            "campp_encoder_id": campp.encoder_id,
            "filter_checkpoint_sha256": pipe.filter_checkpoint_sha256,
            "filter_threshold": settings.filter_threshold,
            "thresholds_source": pipe.thresholds_source,
            "reject_threshold": pipe.reject_threshold,
            "accept_threshold": pipe.accept_threshold,
            "torch_threads": threads,
            "campp_threads": settings.campp_threads,
            "wall_seconds_120_trips": round(wall_sec, 3),
        },
        "positive_trips_100": {
            "total": len(pos_rows),
            "driver_hit_trips": pos_driver_hit,
            "driver_hit_rate_pct": round(100.0 * pos_driver_hit / len(pos_rows), 2),
            "driver_hit_wilson_95_ci": _wilson_ci(pos_driver_hit, len(pos_rows)),
            "any_match_trips": pos_any_match,
            "imposter_false_accept_trips": pos_imposter_accept,
            "driver_events_missed_by_vad": sum(1 for ev in drv_target_events if not ev["detected"]),
            "driver_events_filtered_by_cnn": sum(
                1 for ev in drv_target_events if ev["detected"] and not ev["passed_filter"]
            ),
            "driver_events_manual_review": sum(1 for ev in drv_target_events if ev["reviewed"]),
            "driver_events_rejected": sum(1 for ev in drv_target_events if ev["rejected"]),
            "core_eval_cross_check_driver_hit_trips": core_pos["counts"]["driver_hit_trips"],
        },
        "imposter_only_trips_20": {
            "total": len(neg_rows),
            "false_match_trips": neg_false_match,
            "clean_non_match_trips": neg_clean_block,
            "false_match_rate_pct": round(100.0 * neg_false_match / len(neg_rows), 2),
            "false_match_wilson_95_ci": _wilson_ci(neg_false_match, len(neg_rows)),
            "other_driver_false_accept_events": sum(1 for ev in other_drv_events if ev["accepted"]),
            "passenger_false_accept_events": sum(
                1
                for r in neg_rows
                for ev in r["event_outcomes"]
                if ev["speaker_role"] == "passenger" and ev["accepted"]
            ),
            "core_eval_cross_check_any_match_trips": core_neg["counts"]["any_match_trips"],
        },
        "all_480_events": {
            "total_events": len(all_events),
            "vad_detected": detected_events,
            "vad_event_recall_pct": round(100.0 * detected_events / len(all_events), 2),
            "natural_events": len(nat_events),
            "natural_passed_filter": nat_passed,
            "e2e_natural_speech_recall_pct": round(100.0 * nat_passed / len(nat_events), 2),
            "navigation_events": len(nav_events),
            "navigation_blocked": nav_blocked,
            "navigation_missed_by_vad": nav_missed_vad,
            "navigation_filtered_by_model": nav_filtered_model,
            "e2e_navigation_block_rate_pct": round(100.0 * nav_blocked / len(nav_events), 2),
            "passenger_events": len(psg_events),
            "passenger_false_accepts": sum(1 for ev in psg_events if ev["accepted"]),
            "other_driver_events": len(other_drv_events),
            "other_driver_false_accepts": sum(1 for ev in other_drv_events if ev["accepted"]),
            "navigation_false_accepts": sum(1 for ev in nav_events if ev["accepted"]),
        },
        "latency_16s_trip_ms": {
            "trips": len(lat_sorted),
            "p50": round(statistics.median(lat_sorted), 2),
            "p95": round(lat_sorted[int(0.95 * len(lat_sorted)) - 1], 2),
            "mean": round(statistics.mean(lat_sorted), 2),
            "max": round(max(lat_sorted), 2),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = output_dir / "ledger.json"
    metrics_path = output_dir / "metrics.json"
    ledger_payload = {
        "schema_version": "mixed_trips_120_ledger_v1",
        "manifest_sha256": manifest_sha,
        "runtime": metrics["runtime"],
        "trips": ledger_rows,
    }
    ledger_path.write_text(
        json.dumps(ledger_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    metrics["ledger_sha256"] = _sha256_file(ledger_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    p = metrics["positive_trips_100"]
    n = metrics["imposter_only_trips_20"]
    e = metrics["all_480_events"]
    lat = metrics["latency_16s_trip_ms"]
    md = f"""# 120 段多事件模拟车厢录音端到端实测

使用已冻结的预训练 `Silero VAD ONNX` + `TinyAudioCNN`（过滤阈值 `0.65`）+ `CAM++ ONNX`（`{campp.encoder_id}`）与校准双阈值 `[{pipe.reject_threshold}, {pipe.accept_threshold})`，对 **120 段 16 秒车厢混合录音（共 480 个标注事件）** 完成端到端真实推理，未在测试集调参。

- 冻结清单：[`data/mixed_trips_120_manifest.json`](../../data/mixed_trips_120_manifest.json)（SHA-256：`{manifest_sha}`）
- 逐单账本：[`ledger.json`](./ledger.json)（SHA-256：`{metrics["ledger_sha256"]}`）
- 汇总指标：[`metrics.json`](./metrics.json)
- 复核脚本：`python checks/verify_mixed_trips.py`

## 1. 数据隔离与构成

- 全部事件来自 `test` 划分（9 名 AISHELL-1 测试司机、9 名测试乘客、3 种未见导航音色 51 份独立底音）。
- 每名司机严格仅用首组会话 `S01`（4 段）注册模板，120 段行程的 480 个事件全部来自 `S02..S10` 或乘客/导航片段，与注册集零 `recording_id` / `source_sha256` 交叠。
- **100 段目标司机正例行程**（`MTRIP-001`..`MTRIP-100`）：每段含 1 目标司机 + 1 乘客 + 2 导航播报（4 事件顺序随机，10–16 dB 车厢底噪），100 段使用 100 条互不重复的司机探测片段。
- **20 段冒充者负例行程**（`MTRIP-101`..`MTRIP-120`）：目标司机未发声，含 1 其他测试司机 + 1 乘客 + 2 导航播报，检验冒充场景是否误判匹配。

## 2. 端到端实测结果

| 指标 | 实测结果 | 口径与说明 |
| --- | ---: | --- |
| 100 段正例行程命中目标司机 | **{p["driver_hit_trips"]}/{p["total"]}（{p["driver_hit_rate_pct"]}%）** | Wilson 95% 区间 `{p["driver_hit_wilson_95_ci"]}`；漏检拆解：VAD 漏 `{p["driver_events_missed_by_vad"]}`、CNN 误滤 `{p["driver_events_filtered_by_cnn"]}`、落复核 `{p["driver_events_manual_review"]}`、误拒 `{p["driver_events_rejected"]}` |
| 20 段冒充负例行程误判匹配 | **{n["false_match_trips"]}/{n["total"]}（{n["false_match_rate_pct"]}%）** | Wilson 95% 区间 `{n["false_match_wilson_95_ci"]}`；其他司机误通过 `{n["other_driver_false_accept_events"]}`、乘客误通过 `{n["passenger_false_accept_events"]}` |
| 480 个事件 VAD 检出率 | **{e["vad_detected"]}/{e["total_events"]}（{e["vad_event_recall_pct"]}%）** | 两阶段并集覆盖 ≥ 45% |
| 端到端自然语音通过率 | **{e["natural_passed_filter"]}/{e["natural_events"]}（{e["e2e_natural_speech_recall_pct"]}%）** | 含司机与乘客，经过 VAD 切分 + TinyAudioCNN 过滤 |
| 端到端导航播报拦截率 | **{e["navigation_blocked"]}/{e["navigation_events"]}（{e["e2e_navigation_block_rate_pct"]}%）** | VAD 未检出 `{e["navigation_missed_by_vad"]}` + CNN 过滤 `{e["navigation_filtered_by_model"]}`；导航误匹配 `{e["navigation_false_accepts"]}` |
| 全部 120 段乘客误通过事件 | **{e["passenger_false_accepts"]}/{e["passenger_events"]}** | 乘客与目标司机模板比对达到接受阈值 |
| 单段 16 秒行程 CPU 耗时（P50 / P95） | **{lat["p50"]} ms / {lat["p95"]} ms** | 120 段总耗时 `{metrics["runtime"]["wall_seconds_120_trips"]} s`（PyTorch {threads} 线程、CAM++ {settings.campp_threads} 线程） |
"""
    (output_dir / "README.md").write_text(md, encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build", help="构建 120 段 WAV 并生成冻结清单")
    p_build.add_argument("--raw-root", type=Path, required=True)
    p_build.add_argument("--wav-dir", type=Path, required=True)
    p_build.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT)
    p_build.add_argument("--seed", type=int, default=DEFAULT_SEED)

    p_eval = sub.add_parser("eval", help="按冻结清单执行 120 段真模型端到端评测")
    p_eval.add_argument("--wav-dir", type=Path, required=True)
    p_eval.add_argument("--audio-root", type=Path, required=True)
    p_eval.add_argument("--manifest", type=Path, default=MANIFEST_DEFAULT)
    p_eval.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    p_eval.add_argument("--threads", type=int, default=2)
    p_eval.add_argument("--threshold-mode", choices=["calibrated", "fixed"], default="calibrated")

    args = parser.parse_args()
    if args.cmd == "build":
        build_frozen_manifest(
            raw_root=args.raw_root,
            wav_dir=args.wav_dir,
            manifest_path=args.manifest,
            seed=args.seed,
        )
    else:
        evaluate_frozen_manifest(
            wav_dir=args.wav_dir,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            audio_root=args.audio_root,
            threads=args.threads,
            threshold_mode=args.threshold_mode,
        )


if __name__ == "__main__":
    main()
