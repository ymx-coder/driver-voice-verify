"""整段评测与单请求延迟。两个任务共享临时模板库，禁止复用被测音频注册。"""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from driver_voice_verify.evaluation.segments import extract_embeddings
from driver_voice_verify.schemas import SegmentMetadata
from driver_voice_verify.verification import DriverVoiceVerificationPipeline

_VALID_ROLES = frozenset({"driver", "passenger", "nav_tts"})


def _read_and_validate_wav(path: Path, *, expected_seconds: float | None = None) -> float:
    """实际读取 WAV PCM 数据并核对声明帧数与真实字节数，捕获截断/损坏 WAV，返回时长（秒）。"""
    try:
        with wave.open(str(path), "rb") as fh:
            n_channels = fh.getnchannels()
            sampwidth = fh.getsampwidth()
            framerate = fh.getframerate()
            n_frames = fh.getnframes()
            if n_channels < 1 or sampwidth < 1 or framerate <= 0 or n_frames <= 0:
                raise ValueError(f"WAV 头参数无效: {path.name}")
            if expected_seconds is not None and n_frames != int(round(expected_seconds * framerate)):
                raise ValueError(f"{expected_seconds:g} 秒延迟评测样本时长不符: {path.name}")
            pcm = fh.readframes(n_frames)
    except wave.Error as exc:
        raise ValueError(f"WAV 文件格式损坏: {path.name} ({exc})") from exc
    expected_bytes = n_frames * n_channels * sampwidth
    if len(pcm) != expected_bytes:
        raise ValueError(
            f"WAV 音频数据截断或损坏: {path.name}（声明 {expected_bytes} 字节，实际 {len(pcm)} 字节）。"
        )
    return n_frames / float(framerate)


def _union_length(intervals: list[tuple[float, float]]) -> float:
    """计算一组闭区间的时间并集总长度，防止多窗口重叠部分被重复计数。"""
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    cur_start, cur_end = ordered[0]
    total = 0.0
    for s, e in ordered[1:]:
        if s <= cur_end:
            cur_end = max(cur_end, e)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = s, e
    total += cur_end - cur_start
    return total


def load_manifest(
    data_dir: Path, segments: list[SegmentMetadata]
) -> dict[str, list[dict[str, Any]]]:
    """校验 WAV 完整性与测试集标注一致性，兼容旧清单中的 Windows 路径。"""
    manifest = copy.deepcopy(
        json.loads((data_dir / "sample_wavs_manifest.json").read_text(encoding="utf-8"))
    )
    if not isinstance(manifest, dict):
        raise ValueError("manifest 顶层必须为对象。")
    test = {s.segment_id: s for s in segments if s.split == "test"}
    role_by_id = {s.speaker_id: s.speaker_role for s in test.values()}
    benchmark, trips = manifest["benchmark_3s_wavs"], manifest["mixed_vad_eval_trips"]
    if not benchmark or not trips:
        raise ValueError("缺少延迟样本或多段录音。")
    paths: set[Path] = set()
    seen_segment_ids: set[object] = set()
    for item in benchmark + trips:
        seg_id = item.get("segment_id")
        if seg_id is not None:
            if seg_id in seen_segment_ids:
                raise ValueError(f"manifest segment_id 重复: {seg_id}")
            seen_segment_ids.add(seg_id)
        raw_path = item["path"]
        if isinstance(raw_path, Path):
            path = raw_path.resolve()
        elif isinstance(raw_path, str):
            path = (data_dir / raw_path.replace("\\", "/")).resolve()
        else:
            raise ValueError("manifest path 必须为字符串。")
        if path in paths or not path.is_relative_to(data_dir.resolve()) or not path.is_file():
            raise ValueError(f"WAV 样本文件无效或重复 {path.name}")
        paths.add(path)
        item["path"] = path
    for item in benchmark:
        seg = test.get(item["segment_id"])
        if (
            not seg
            or seg.speaker_id != item["speaker_id"]
            or seg.speaker_role != item["speaker_role"]
        ):
            raise ValueError("耗时评测样本必须来自测试集。")
        _read_and_validate_wav(item["path"], expected_seconds=3.0)
    for trip in trips:
        if role_by_id.get(trip["target_driver_id"]) != "driver":
            raise ValueError("目标司机不属于测试集。")
        trip_duration = _read_and_validate_wav(trip["path"])
        gt_events = trip.get("ground_truth_intervals")
        if not isinstance(gt_events, list) or not gt_events:
            raise ValueError("多段录音缺少有效的 ground_truth_intervals 列表。")
        prev_start: float | None = None
        prev_end: float | None = None
        for event in gt_events:
            role = event.get("speaker_role")
            if role not in _VALID_ROLES:
                raise ValueError(f"多段录音事件角色无效: {role}")
            if role_by_id.get(event.get("speaker_id")) != role:
                raise ValueError("多段录音引用了测试集以外的身份。")
            start_sec = event.get("start_sec")
            end_sec = event.get("end_sec")
            if (
                isinstance(start_sec, bool)
                or isinstance(end_sec, bool)
                or not isinstance(start_sec, (int, float))
                or not isinstance(end_sec, (int, float))
                or not math.isfinite(start_sec)
                or not math.isfinite(end_sec)
            ):
                raise ValueError("ground_truth_intervals 起止时间必须为有限数值。")
            if start_sec < 0.0 or end_sec <= start_sec or end_sec > trip_duration + 1e-3:
                raise ValueError(
                    f"ground_truth_intervals 时间区间 [{start_sec}, {end_sec}] 越界或无序（音频时长 {trip_duration:.3f}s）。"
                )
            if prev_start is not None and start_sec < prev_start:
                raise ValueError("ground_truth_intervals 必须按开始时间升序排列。")
            if prev_end is not None and start_sec < prev_end:
                raise ValueError("ground_truth_intervals 事件不得重叠。")
            prev_start = float(start_sec)
            prev_end = float(end_sec)
            # 字段契约统一：缺失时按角色补齐，存在时必须是 0/1 整数且与角色一致，
            # 避免评测阶段直接取键 KeyError 或字符串/布尔值被静默接受。
            expected_natural = int(role != "nav_tts")
            if "is_natural_speech" not in event or event["is_natural_speech"] is None:
                event["is_natural_speech"] = expected_natural
            elif (
                isinstance(event["is_natural_speech"], bool)
                or not isinstance(event["is_natural_speech"], int)
                or event["is_natural_speech"] not in (0, 1)
                or event["is_natural_speech"] != expected_natural
            ):
                raise ValueError("ground_truth_intervals 中 is_natural_speech 与角色不符。")
            origin = test.get(event.get("segment_id"))
            if event.get("segment_id") and (
                origin is None
                or origin.speaker_id != event["speaker_id"]
                or origin.speaker_role != role
            ):
                raise ValueError("行程事件和测试集原片段不匹配。")
            if "audio_root" in manifest and not origin:
                raise ValueError("文件语料的行程缺少源 segment_id，无法核对模板与探测片段隔离。")
    return manifest


def enroll_test_drivers(
    pipeline: DriverVoiceVerificationPipeline,
    manifest: dict[str, list[dict[str, Any]]],
    segments: list[SegmentMetadata],
    features: np.ndarray,
    *,
    audio_root: Path | None = None,
) -> dict[str, list[str]]:
    benchmark_ids = {item["segment_id"] for item in manifest["benchmark_3s_wavs"]}
    # 同一条源语音可能又被加噪、裁剪后编入行程。注册时须剔除整条源录音。
    trip_ids = {
        event["segment_id"]
        for trip in manifest["mixed_vad_eval_trips"]
        for event in trip["ground_truth_intervals"]
        if "segment_id" in event
    }
    probes = benchmark_ids | trip_ids
    excluded = {s.recording_id for s in segments if s.segment_id in probes}
    # 同源副本（重编码/加噪/裁剪）即使 recording_id 不同也不得进注册池：
    # 按探测片段的 source_sha256 全量排除，并纳入清单事件自带的源指纹。
    excluded_sources = {
        source
        for s in segments
        if s.segment_id in probes
        for source in [getattr(s, "source_sha256", None)]
        if source
    }
    for trip in manifest["mixed_vad_eval_trips"]:
        for event in trip["ground_truth_intervals"]:
            if event.get("source_sha256"):
                excluded_sources.add(event["source_sha256"])
    for item in manifest["benchmark_3s_wavs"]:
        if item.get("source_sha256"):
            excluded_sources.add(item["source_sha256"])
    enrolled = {}
    drivers = {item["target_driver_id"] for item in manifest["mixed_vad_eval_trips"]}
    drivers.update(
        item["speaker_id"]
        for item in manifest["benchmark_3s_wavs"]
        if item["speaker_role"] == "driver"
    )
    for driver in sorted(drivers):
        indices = [
            i
            for i, s in enumerate(segments)
            if s.split == "test"
            and s.speaker_id == driver
            and s.segment_id not in probes
            and s.recording_id not in excluded
            and getattr(s, "source_sha256", None) not in excluded_sources
        ][:4]
        if not indices:
            raise ValueError(f"没有可独立注册的司机片段 {driver}")
        vectors = extract_embeddings(
            pipeline.campp,
            pipeline.settings.data_dir,
            segments,
            features,
            indices,
            audio_root=audio_root,
        )
        pipeline.store.enroll_driver(driver, list(vectors), encoder_id=pipeline.campp.encoder_id)
        enrolled[driver] = [segments[i].segment_id for i in indices]
    return enrolled


def _pct(numerator: int, denominator: int) -> float | None:
    return round(100 * numerator / denominator, 2) if denominator else None


def eval_end_to_end_vad_trips(
    pipeline: DriverVoiceVerificationPipeline, trips: list[dict[str, Any]]
) -> dict[str, Any]:
    """按标注事件归因（两阶段并集覆盖归因）。录音包含匹配片段时，区分命中的是司机还是乘客。"""
    counts: dict[str, int] = {
        "any_match_trips": 0,
        "detected": 0,
        "events": 0,
        "natural": 0,
        "natural_passed": 0,
        "passenger_events": 0,
        "passenger_compared": 0,
        "passenger_accepts": 0,
        "driver_events": 0,
        "driver_compared": 0,
        "driver_accepted": 0,
        "driver_missed": 0,
        "driver_filtered": 0,
        "driver_review": 0,
        "driver_rejected": 0,
        "navigation": 0,
        "navigation_missed_by_vad": 0,
        "navigation_filtered_by_model": 0,
        "navigation_blocked": 0,
        "trips_with_driver": 0,
        "driver_hit_trips": 0,
        "passenger_hit_without_driver_hit_trips": 0,
        "other_driver_events": 0,
        "other_driver_compared": 0,
        "other_driver_accepts": 0,
        "navigation_accepts": 0,
        "any_match_trips_attributed": 0,
        "unattributed_accept_windows": 0,
        "low_coverage_accept_windows": 0,
        "ambiguous_accept_windows": 0,
        "trips_with_unattributed_accept": 0,
    }
    for trip in trips:
        path: Path = trip["path"]
        response = pipeline.verify_recording_bytes(
            driver_id=trip["target_driver_id"],
            raw_bytes=path.read_bytes(),
            filename=path.name,
            create_review_ticket=False,
        )
        counts["any_match_trips"] += int(response.overall_decision == "ACCEPT_MATCH")
        driver_present = driver_hit = passenger_hit = False
        attributed_accept = False

        gt_events = trip["ground_truth_intervals"]
        # 阶段 1：先将每个预测窗口唯一归属给交叠占比超过 50% 的主交叠真值事件，防止跨多人窗口重复计数
        assigned_windows: list[list[Any]] = [[] for _ in gt_events]
        ambiguous_ids: set[int] = set()
        for seg in response.segments:
            if seg.cosine_similarity is None and seg.decision == "MANUAL_REVIEW":
                continue  # 无窗 manual 不参与事件归因
            seg_dur = seg.end_sec - seg.start_sec
            if seg_dur <= 0:
                continue
            shares = [
                min(event["end_sec"], seg.end_sec) - max(event["start_sec"], seg.start_sec)
                for event in gt_events
            ]
            best_shared = max(shares, default=0.0)
            winners = [i for i, s in enumerate(shares) if s == best_shared and s > 0]
            if len(winners) > 1:
                ambiguous_ids.add(id(seg))
                continue
            if winners and best_shared > 0.5 * seg_dur:
                assigned_windows[winners[0]].append(seg)
        counts["ambiguous_accept_windows"] += sum(
            1
            for s in response.segments
            if s.decision == "ACCEPT_MATCH" and id(s) in ambiguous_ids
        )
        # 未归因接受窗口：交叠 ≤50%（静音/跨事件/异司机碎片）却被 ACCEPT，
        # 不得冒充事件级命中；单独计数并与归因命中率分开报告。
        assigned_ids = {id(s) for windows in assigned_windows for s in windows}
        unattributed_accepts = [
            s
            for s in response.segments
            if s.decision == "ACCEPT_MATCH" and id(s) not in assigned_ids
        ]
        counts["unattributed_accept_windows"] += len(unattributed_accepts)
        counts["trips_with_unattributed_accept"] += int(bool(unattributed_accepts))

        # 阶段 2：按同一事件全部归属窗口的时间并集覆盖率（≥45%）判断是否检出，避免长事件被切分漏算
        for idx, event in enumerate(gt_events):
            start, end = float(event["start_sec"]), float(event["end_sec"])
            ev_dur = end - start
            candidates = assigned_windows[idx]
            clamped = [
                (max(start, float(s.start_sec)), min(end, float(s.end_sec)))
                for s in candidates
                if min(end, float(s.end_sec)) > max(start, float(s.start_sec))
            ]
            covered = _union_length(clamped)
            matches = candidates if (ev_dur > 0 and covered >= 0.45 * ev_dur) else []
            if not matches and candidates:
                low_accepts = [s for s in candidates if s.decision == "ACCEPT_MATCH"]
                counts["low_coverage_accept_windows"] += len(low_accepts)
                counts["unattributed_accept_windows"] += len(low_accepts)
                if low_accepts:
                    counts["trips_with_unattributed_accept"] += 1

            passed = any(s.passed_broadcast_filter for s in matches)
            counts["detected"] += int(bool(matches))
            counts["events"] += 1
            if any(s.decision == "ACCEPT_MATCH" for s in matches):
                attributed_accept = True
            is_natural = event.get("is_natural_speech", int(event["speaker_role"] != "nav_tts"))
            if is_natural:
                counts["natural"] += 1
                counts["natural_passed"] += int(passed)
                # 同一事件被切成多段时，按匹配、待复核、拒绝的优先级只计一次。
                decisions = {s.decision for s in matches}
                accepted = "ACCEPT_MATCH" in decisions
                compared = any(s.cosine_similarity is not None for s in matches)
                if event["speaker_role"] == "passenger":
                    passenger_hit |= accepted
                    counts["passenger_events"] += 1
                    counts["passenger_compared"] += int(compared)
                    counts["passenger_accepts"] += int(accepted)
                elif event["speaker_role"] == "driver" and (
                    event["speaker_id"] != trip["target_driver_id"]
                ):
                    # 异司机事件是冒充者样本，必须进误接受分母。
                    counts["other_driver_events"] += 1
                    counts["other_driver_compared"] += int(compared)
                    counts["other_driver_accepts"] += int(accepted)
                elif event["speaker_id"] == trip["target_driver_id"]:
                    driver_present = True
                    driver_hit |= accepted
                    counts["driver_events"] += 1
                    counts["driver_compared"] += int(compared)
                    counts["driver_accepted"] += int(accepted)
                    counts["driver_missed"] += int(not matches)
                    counts["driver_filtered"] += int(bool(matches) and not passed)
                    counts["driver_review"] += int(not accepted and "MANUAL_REVIEW" in decisions)
                    counts["driver_rejected"] += int(
                        not accepted
                        and "MANUAL_REVIEW" not in decisions
                        and "REJECT_MISMATCH" in decisions
                    )
            else:
                missed_by_vad = not matches
                counts["navigation"] += 1
                counts["navigation_accepts"] += int(
                    any(s.decision == "ACCEPT_MATCH" for s in matches)
                )
                counts["navigation_missed_by_vad"] += int(missed_by_vad)
                counts["navigation_filtered_by_model"] += int((not missed_by_vad) and (not passed))
                counts["navigation_blocked"] += int(not passed)
        counts["any_match_trips_attributed"] += int(attributed_accept)
        counts["trips_with_driver"] += int(driver_present)
        counts["driver_hit_trips"] += int(driver_hit)
        counts["passenger_hit_without_driver_hit_trips"] += int(passenger_hit and not driver_hit)

    return {
        "trips_evaluated": len(trips),
        "thresholds_source": pipeline.thresholds_source,
        "applied_thresholds": {
            "reject": pipeline.reject_threshold,
            "accept": pipeline.accept_threshold,
        },
        "counts": dict(counts),
        "vad_speech_event_recall_pct": _pct(counts["detected"], counts["events"]),
        "e2e_natural_speech_recall_pct": _pct(counts["natural_passed"], counts["natural"]),
        "e2e_nontarget_filter_rate_pct": _pct(counts["navigation_blocked"], counts["navigation"]),
        "any_match_trip_rate_pct": _pct(counts["any_match_trips"], len(trips)),
        "driver_hit_trip_rate_pct": _pct(counts["driver_hit_trips"], counts["trips_with_driver"]),
        "driver_event_accept_rate_pct": _pct(counts["driver_accepted"], counts["driver_events"]),
        "driver_compared_false_reject_rate_pct": _pct(
            counts["driver_rejected"], counts["driver_compared"]
        ),
        "passenger_event_false_accept_rate_pct": _pct(
            counts["passenger_accepts"], counts["passenger_events"]
        ),
        "passenger_compared_false_accept_rate_pct": _pct(
            counts["passenger_accepts"], counts["passenger_compared"]
        ),
        "other_driver_event_false_accept_rate_pct": _pct(
            counts["other_driver_accepts"], counts["other_driver_events"]
        ),
        "other_driver_compared_false_accept_rate_pct": _pct(
            counts["other_driver_accepts"], counts["other_driver_compared"]
        ),
        # 全部冒充者（乘客 + 异司机）合并误接受率，异司机不再被漏出分母。
        "imposter_event_false_accept_rate_pct": _pct(
            counts["passenger_accepts"] + counts["other_driver_accepts"],
            counts["passenger_events"] + counts["other_driver_events"],
        ),
        "imposter_compared_false_accept_rate_pct": _pct(
            counts["passenger_accepts"] + counts["other_driver_accepts"],
            counts["passenger_compared"] + counts["other_driver_compared"],
        ),
        "navigation_event_false_accept_rate_pct": _pct(
            counts["navigation_accepts"], counts["navigation"]
        ),
        # any_match 含未归因窗口触发；归因口径单独给出，两者差即未归因贡献。
        "attributed_any_match_trip_rate_pct": _pct(
            counts["any_match_trips_attributed"], len(trips)
        ),
        "any_match_scope_note": (
            "any_match_trip_rate_pct 由整段 overall_decision 触发，含交叠≤50% 的"
            "未归因窗口；attributed_any_match_trip_rate_pct 仅计归因到真值事件的接受。"
        ),
    }


def _stats(samples: list[float]) -> dict[str, float]:
    """样本不足时保留空统计，避免把缺失的完整链路耗时显示成 0 ms。"""
    if not samples:
        return {}
    return {
        **{f"p{q}": round(float(np.percentile(samples, q)), 2) for q in (50, 90, 95, 99)},
        "mean": round(float(np.mean(samples)), 2),
    }


def _cpu_model() -> str:
    """Docker/Linux 上 platform.processor() 常为空，只给指令集无法复核机器配置。"""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return platform.processor() or platform.machine()


def benchmark_3s_cpu_latency(
    pipeline: DriverVoiceVerificationPipeline, items: list[dict[str, Any]], *, skip_cli: bool
) -> dict[str, Any]:
    """测量文件解码至同步返回，不含网络、模型初始化、模板注册及复核工单写入。"""
    if not items:
        raise ValueError("延迟评测样本列表不能为空。")
    reference = next(
        (w["speaker_id"] for w in items if w.get("speaker_role") == "driver"),
        None,
    )
    if reference is None:
        raise ValueError("延迟评测样本至少需要包含 1 条 driver 角色样本作为参考模板。")
    metrics: dict[str, Any] = {
        "samples_benchmarked": len(items),
        "warmups_per_backend": min(5, len(items)),
        "segment_duration_sec": 3.0,
        "device": "cpu",
        "concurrency": 1,
        "torch_threads": torch.get_num_threads(),
        "cpu_model": _cpu_model(),
        "logical_cores": os.cpu_count(),
        "os": platform.system(),
        "torch_version": str(torch.__version__),
        "scope": "decode, VAD, filter, optional speaker comparison; no HTTP or review ticket",
    }
    paths = {"pyav": "pyav_ffmpeg_c_api_e2e_ms"}
    if not skip_cli:
        paths["ffmpeg_cli"] = "ffmpeg_cli_subprocess_e2e_ms"
    total_fallbacks = 0
    for backend, key in paths.items():
        elapsed, scored = [], []
        rows = []
        decisions: Counter[str] = Counter()
        backend_fallbacks = 0
        # 两条解码路径分别预热。独立外部计时，记录快速退出样本对分位数及解码回退次数的影响。
        for i, item in enumerate(items[:5] + items):
            # 司机用本人独立注册模板，其余输入才与固定参考司机比对。
            target = item["speaker_id"] if item["speaker_role"] == "driver" else reference
            start = time.perf_counter_ns()
            response = pipeline.verify_segment_file(
                driver_id=target,
                audio_path=item["path"],
                create_review_ticket=False,
                decoder_backend=backend,
            )
            duration = (time.perf_counter_ns() - start) / 1e6
            if i < metrics["warmups_per_backend"]:
                continue
            decoder_used = getattr(pipeline, "last_decoder_used", backend)
            if decoder_used != backend:
                backend_fallbacks += 1
            elapsed.append(duration)
            decisions[response.decision] += 1
            if response.cosine_similarity is not None:
                scored.append(duration)
            rows.append(
                {
                    "segment_id": item.get("segment_id"),
                    "role": item["speaker_role"],
                    "template_id": target,
                    "elapsed_ms": round(duration, 6),
                    "compared": response.cosine_similarity is not None,
                    "decision": response.decision,
                    "decoder_used": decoder_used,
                }
            )
        total_fallbacks += backend_fallbacks
        metrics[key] = _stats(elapsed)
        metrics[backend + "_comparisons"] = {
            "completed": len(scored),
            "decoder_fallbacks": backend_fallbacks,
            "latency_ms": _stats(scored),
            "decisions": dict(decisions),
            "trials": rows,
        }
    metrics["decoder_fallbacks"] = total_fallbacks
    return metrics
