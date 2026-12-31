"""整段评测与单请求延迟。两个任务共享临时模板库，禁止复用被测音频注册。"""

from __future__ import annotations

import json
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


def load_manifest(
    data_dir: Path, segments: list[SegmentMetadata]
) -> dict[str, list[dict[str, Any]]]:
    """校验 WAV 与测试集的一致性，兼容旧清单中的 Windows 路径。"""
    manifest = json.loads((data_dir / "sample_wavs_manifest.json").read_text(encoding="utf-8"))
    test = {s.segment_id: s for s in segments if s.split == "test"}
    role_by_id = {s.speaker_id: s.speaker_role for s in test.values()}
    benchmark, trips = manifest["benchmark_3s_wavs"], manifest["mixed_vad_eval_trips"]
    if not benchmark or not trips:
        raise ValueError("缺少延迟样本或多段录音。")
    paths: set[Path] = set()
    for item in benchmark + trips:
        path = (data_dir / item["path"].replace("\\", "/")).resolve()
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
        with wave.open(str(item["path"]), "rb") as fh:
            if fh.getnframes() != 3 * fh.getframerate():
                raise ValueError("3 秒延迟评测样本时长不符。")
    for trip in trips:
        if role_by_id.get(trip["target_driver_id"]) != "driver":
            raise ValueError("目标司机不属于测试集。")
        for event in trip["ground_truth_intervals"]:
            if role_by_id.get(event["speaker_id"]) != event["speaker_role"]:
                raise ValueError("多段录音引用了测试集以外的身份。")
            origin = test.get(event.get("segment_id"))
            if event.get("segment_id") and (
                origin is None
                or origin.speaker_id != event["speaker_id"]
                or origin.speaker_role != event["speaker_role"]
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
            if s.split == "test" and s.speaker_id == driver and s.recording_id not in excluded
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
    """按标注事件归因。录音包含匹配片段时，还要区分命中的是司机还是乘客。"""
    counts: Counter[str] = Counter()
    for trip in trips:
        path: Path = trip["path"]
        response = pipeline.verify_recording_bytes(
            driver_id=trip["target_driver_id"], raw_bytes=path.read_bytes(), filename=path.name
        )
        counts["any_match_trips"] += int(response.overall_decision == "ACCEPT_MATCH")
        driver_present = driver_hit = passenger_hit = False
        for event in trip["ground_truth_intervals"]:
            start, end = event["start_sec"], event["end_sec"]
            # 要求覆盖至少 45% 的标注时长。一个跨越多人的长窗口不应同时记为多人命中。
            matches = []
            for seg in response.segments:
                shared = min(end, seg.end_sec) - max(start, seg.start_sec)
                if shared >= 0.45 * (end - start) and shared > 0.5 * (seg.end_sec - seg.start_sec):
                    matches.append(seg)
            passed = any(s.passed_broadcast_filter for s in matches)
            counts["detected"] += bool(matches)
            counts["events"] += 1
            if event["is_natural_speech"]:
                counts["natural"] += 1
                counts["natural_passed"] += passed
                # 同一事件可能被切成多段，按匹配、待复核、拒绝的优先级只计一次。
                decisions = {s.decision for s in matches}
                accepted = "ACCEPT_MATCH" in decisions
                compared = any(s.cosine_similarity is not None for s in matches)
                if event["speaker_role"] == "passenger":
                    passenger_hit |= accepted
                    counts["passenger_events"] += 1
                    counts["passenger_compared"] += compared
                    counts["passenger_accepts"] += accepted
                elif event["speaker_id"] == trip["target_driver_id"]:
                    driver_present = True
                    driver_hit |= accepted
                    counts["driver_events"] += 1
                    counts["driver_compared"] += compared
                    counts["driver_accepted"] += accepted
                    counts["driver_missed"] += not matches
                    counts["driver_filtered"] += bool(matches) and not passed
                    counts["driver_review"] += not accepted and "MANUAL_REVIEW" in decisions
                    counts["driver_rejected"] += (
                        not accepted
                        and "MANUAL_REVIEW" not in decisions
                        and "REJECT_MISMATCH" in decisions
                    )
            else:
                counts["navigation"] += 1
                counts["navigation_missed_by_vad"] += not matches
                counts["navigation_blocked"] += not passed
        counts["trips_with_driver"] += driver_present
        counts["driver_hit_trips"] += driver_hit
        counts["passenger_hit_without_driver_hit_trips"] += passenger_hit and not driver_hit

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
    reference = next(w["speaker_id"] for w in items if w["speaker_role"] == "driver")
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
    for backend, key in paths.items():
        elapsed, scored = [], []
        rows = []
        decisions: Counter[str] = Counter()
        # 两条解码路径分别预热。独立外部计时，记录快速退出样本对分位数的影响。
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
                }
            )
        metrics[key] = _stats(elapsed)
        metrics[backend + "_comparisons"] = {
            "completed": len(scored),
            "latency_ms": _stats(scored),
            "decisions": dict(decisions),
            "trials": rows,
        }
    return metrics
