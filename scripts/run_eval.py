"""独立评测文件语料或合成样本，同时报告固定阈值与校准阈值。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from driver_voice_verify.adapters import (  # noqa: E402
    MockReviewLLMClient,
    create_campp_adapter,
    create_vad_adapter,
)
from driver_voice_verify.config import get_settings  # noqa: E402
from driver_voice_verify.data import verify_no_leakage  # noqa: E402
from driver_voice_verify.data.corpus import load_dataset  # noqa: E402
from driver_voice_verify.evaluation.recordings import (  # noqa: E402
    benchmark_3s_cpu_latency,
    enroll_test_drivers,
    eval_end_to_end_vad_trips,
    load_manifest,
)
from driver_voice_verify.evaluation.report import render_markdown_report  # noqa: E402
from driver_voice_verify.evaluation.segments import (  # noqa: E402
    FIXED_THRESHOLDS,
    calibrate_and_eval_speaker_verification,
    eval_broadcast_filter_on_test,
)
from driver_voice_verify.models import (  # noqa: E402
    TinyAudioCNN,
    count_parameters,
    count_residual_blocks,
)
from driver_voice_verify.verification import (  # noqa: E402
    DriverVoiceVerificationPipeline,
    VoiceTemplateStore,
)


def corpus_info(data_dir: Path, segments: list) -> dict[str, Any]:
    """音频路径只用来读文件，不能据此推断数据来自公开数据集。"""
    labeled = (data_dir / "segments.jsonl").is_file()
    if not labeled:
        return {"kind": "synthetic"}
    summary = data_dir / "dataset_summary.json"
    info = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}
    source = info.get("data_source", {})
    speakers = {s.speaker_id for s in segments if s.is_natural_speech}
    voices = {s.speaker_id for s in segments if not s.is_natural_speech}
    public = (
        isinstance(source, dict)
        and "AISHELL-1" in str(source.get("natural_speech"))
        and "Microsoft Edge" in str(source.get("navigation_broadcast"))
        and info.get("integrity", {}).get("total_segments") == len(segments)
        and speakers
        and voices
        and all(name.startswith("AISHELL_") for name in speakers)
        and all(name.startswith("NAV_") for name in voices)
    )
    return {
        "kind": "aishell_tts" if public else "file",
        "speakers": len(speakers),
        "navigation_voices": len(voices),
    }


def _atomic_write_text(target: Path, content: str) -> None:
    """使用同目录临时文件 + fsync + os.replace 原子写入文件。"""
    target.parent.mkdir(parents=True, exist_ok=True)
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
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _fingerprint_key(path: Path) -> str:
    """指纹键用相对项目根的完整路径（或绝对路径），避免同名文件互相覆盖。"""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _input_fingerprints(settings: Any, ckpt: Path) -> dict[str, str]:
    """评测前计算全部输入指纹：权重、ONNX、数据、阈值来源文件。"""
    candidates = [
        ckpt,
        ckpt.with_name("train_summary.json"),
        settings.checkpoints_dir / "calibration_thresholds.json",
        settings.data_dir / "sample_wavs_manifest.json",
        settings.data_dir / "dataset_summary.json",
        settings.data_dir / "segments.jsonl",
        settings.data_dir / "features.npy",
        settings.data_dir / "segments_5973.jsonl",
        settings.data_dir / "features_5973.npy",
        settings.data_dir / "speakers.json",
    ]
    for attr in ("silero_vad_onnx_path", "campp_onnx_path"):
        value = getattr(settings, attr, "")
        if value:
            candidates.append(Path(value))
            # ONNX external data 权重文件一并指纹。
            try:
                from driver_voice_verify.adapters.camplusplus import _external_data_files

                candidates.extend(_external_data_files(Path(value)))
            except Exception:
                pass
    for attr in ("campp_checkpoint_path", "local_campp_checkpoint_path"):
        value = getattr(settings, attr, "")
        if value:
            candidates.append(Path(value))
    candidates.append(settings.checkpoints_dir / "campp_local_192.pt")
    manifest_path = settings.data_dir / "sample_wavs_manifest.json"
    if manifest_path.is_file():
        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            for key in ("benchmark_3s_wavs", "mixed_vad_eval_trips"):
                for item in manifest_data.get(key, []):
                    if isinstance(item, dict) and isinstance(item.get("path"), str):
                        candidates.append(settings.data_dir / item["path"].replace("\\", "/"))
        except (ValueError, OSError):
            pass
    fingerprints: dict[str, str] = {}
    for path in candidates:
        if Path(path).is_file():
            with Path(path).open("rb") as handle:
                fingerprints[_fingerprint_key(Path(path))] = hashlib.file_digest(
                    handle, "sha256"
                ).hexdigest()
    return fingerprints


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
    except Exception:
        return None
    commit = proc.stdout.strip()
    if proc.returncode != 0 or not commit:
        return None
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10, check=False,
        )
        diff = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, timeout=30, check=False,
        )
        dirty = hashlib.sha256(
            status.stdout.encode() + diff.stdout
        ).hexdigest()[:16]
        return f"{commit}+dirty.{dirty}" if status.stdout.strip() else commit
    except Exception:
        return commit


def _evidence_overlap(manifest: dict[str, Any], segments: list) -> dict[str, Any]:
    """披露 benchmark/trip/片段评测共用源片段的交叠，三组不是独立证据。"""
    bench_ids = {item.get("segment_id") for item in manifest.get("benchmark_3s_wavs", [])}
    trip_ids = {
        event.get("segment_id")
        for trip in manifest.get("mixed_vad_eval_trips", [])
        for event in trip.get("ground_truth_intervals", [])
    }
    bench_ids.discard(None)
    trip_ids.discard(None)
    test_ids = {s.segment_id for s in segments if s.split == "test"}
    return {
        "benchmark_segment_ids": len(bench_ids),
        "trip_event_segment_ids": len(trip_ids),
        "benchmark_trip_overlap_segment_ids": len(bench_ids & trip_ids),
        "benchmark_in_test_segments": len(bench_ids & test_ids),
        "trip_events_in_test_segments": len(trip_ids & test_ids),
        "note": (
            "benchmark、trip 与片段级评测共用同一批 test 源片段（交叠数见上），"
            "三组结果不是相互独立的证据，不得按独立样本合并解读。"
        ),
    }


def run_all_evaluations(
    *,
    output_dir: Path | None = None,
    threads: int = 2,
    threshold_mode: str | None = None,
    require_pretrained: bool = False,
    skip_cli: bool = False,
    audio_root: Path | None = None,
    save_calibration: bool = False,
) -> dict[str, Any]:
    """使用同一组适配器贯穿片段评测、整段评测和计时，遇到降级立即停止。"""
    if threads < 1:
        raise ValueError("计算线程数应至少为 1。")
    torch.set_num_threads(threads)
    settings = get_settings()
    mode = threshold_mode or settings.threshold_mode
    if mode not in {"fixed", "calibrated"}:
        raise ValueError("请选择 fixed 或 calibrated。")
    started = datetime.now(UTC)
    output = output_dir or (settings.reports_dir / started.strftime("run-%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=True)
    try:
        lock_fd = os.open(output / ".eval.lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise FileExistsError(f"{output} 已有评测在运行或未清理，请换用新目录。") from exc
    os.write(lock_fd, str(os.getpid()).encode())
    os.close(lock_fd)
    threshold_file = output / "calibration_thresholds.json"
    if any(
        (output / name).exists() for name in ("metrics.json", "eval_report.md", threshold_file.name)
    ):
        raise FileExistsError(f"{output} 已有评测或校准文件，请换用新目录。")

    settings.calibration_thresholds_path = threshold_file
    settings.threshold_mode = mode
    settings.verify_reject_threshold, settings.verify_accept_threshold = FIXED_THRESHOLDS
    segments, features = load_dataset(settings.data_dir)
    manifest = load_manifest(settings.data_dir, segments)
    resolved_audio_root = (
        audio_root
        or settings.audio_root
        or (Path(manifest["audio_root"]) if isinstance(manifest.get("audio_root"), str) else None)
    )
    ckpt = settings.filter_checkpoint_path
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"缺少播报过滤权重 {ckpt}，请先运行 python scripts/train_models.py --filter-only。"
        )
    filter_model = TinyAudioCNN()
    filter_model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    filter_model.eval()
    vad = create_vad_adapter(settings)
    campp = create_campp_adapter(settings)
    adapters = (vad.mode, campp.mode, campp.encoder_id)
    pretrained = adapters[:2] == ("silero_onnx", "campp_onnx")
    if require_pretrained and not pretrained:
        raise RuntimeError(f"严格模式要求 Silero VAD 和 CAM++ ONNX，实际适配器为 {adapters}")
    if any("fallback" in name for name in adapters) or campp.encoder_id.endswith(":untrained"):
        raise RuntimeError("评测要求指定模型和有效权重，请检查配置。")
    if campp.mode == "campp_endpoint":
        raise ValueError("本地 CPU 计时不支持远端声纹服务，请使用本地权重。")

    # 输入指纹在评测开始前计算，评测后复核未被改动（见下方）。
    fingerprints_before = _input_fingerprints(settings, ckpt)
    cal, test = calibrate_and_eval_speaker_verification(
        campp=campp,
        segments=segments,
        features=features,
        data_dir=settings.data_dir,
        audio_root=resolved_audio_root,
        thresholds_artifact_path=threshold_file,
        filter_model=filter_model,
        filter_threshold=settings.filter_threshold,
    )
    filter_metrics = eval_broadcast_filter_on_test(
        filter_model, segments, features, threshold=settings.filter_threshold
    )
    # 只用临时模板库和本地工单说明，评测不会向外部服务发送复核信息。
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        pipeline = DriverVoiceVerificationPipeline(
            settings=settings,
            filter_model=filter_model,
            vad_adapter=vad,
            campp_adapter=campp,
            review_llm=MockReviewLLMClient(),
            store=VoiceTemplateStore(Path(tmp) / "enrollment.sqlite3"),
            use_calibrated_thresholds=mode == "calibrated",
        )
        enrollment = enroll_test_drivers(
            pipeline, manifest, segments, features, audio_root=resolved_audio_root
        )
        trips = eval_end_to_end_vad_trips(pipeline, manifest["mixed_vad_eval_trips"])
        latency = benchmark_3s_cpu_latency(
            pipeline, manifest["benchmark_3s_wavs"], skip_cli=skip_cli
        )
    if (vad.mode, campp.mode, campp.encoder_id) != adapters:
        raise RuntimeError("评测期间模型发生降级，结果已作废。")

    corpus = corpus_info(settings.data_dir, segments)
    fingerprints_after = _input_fingerprints(settings, ckpt)
    if fingerprints_after != fingerprints_before:
        changed = sorted(
            key
            for key in set(fingerprints_before) | set(fingerprints_after)
            if fingerprints_before.get(key) != fingerprints_after.get(key)
        )
        raise RuntimeError(f"评测期间输入文件发生变化，结果作废：{changed}")
    fingerprints = fingerprints_before
    metrics: dict[str, Any] = {
        "project": "driver-voice-verify",
        "evaluated_at_utc": started.isoformat(),
        "corpus": corpus,
        "input_sha256": fingerprints,
        "input_fingerprints_computed": "before_evaluation_and_reverified_after",
        "git_commit": _git_commit(),
        "filter_threshold": settings.filter_threshold,
        "filter_threshold_source": (
            "settings.filter_threshold（默认或 train_summary.json 的 "
            "val_tuned_filter_threshold，见 config 加载逻辑）"
        ),
        "evidence_overlap": _evidence_overlap(manifest, segments),
        "trip_and_benchmark_enrollment": enrollment,
        "verification_mode": {
            "aishell_tts": "public_audio",
            "file": "file_audio",
            "synthetic": "synthetic",
        }[corpus["kind"]]
        + ("_onnx" if pretrained else "_partial_or_local"),
        "runtime": {
            "vad_mode": vad.mode,
            "campp_mode": campp.mode,
            "encoder_id": campp.encoder_id,
            "audio_decoder_backend": settings.audio_decoder_backend,
            "threshold_mode": mode,
            "review_llm_mode": pipeline.review_llm.mode,
        },
        "dataset_integrity": verify_no_leakage(segments),
        "model_footprint": {
            "residual_blocks": count_residual_blocks(filter_model),
            "param_count": count_parameters(filter_model),
            "fp32_checkpoint_mb": round(ckpt.stat().st_size / 1e6, 3),
            "embedding_dim": campp.embedding_dim,
        },
        "broadcast_filter_test": filter_metrics,
        "calibration_verification": cal,
        "test_speaker_verification": test,
        "end_to_end_vad_trips_test": trips,
        "latency_benchmark_3s_cpu": latency,
    }
    targets_met = bool(cal["calibrated_operating_point"]["targets_met"])
    calibration_planned = bool(save_calibration and targets_met)
    if save_calibration and not targets_met:
        print(
            "[警告] 本次校准未同时达到 FAR/FRR 目标（targets_met=False），"
            "已跳过更新 checkpoints/calibration_thresholds.json。",
            flush=True,
        )
    # 先把评测证据（metrics + 报告）完整落盘，再更新线上阈值：
    # 报告生成/落盘失败时线上阈值保持原样，不会出现无证据的阈值替换。
    metrics["calibration_checkpoint_updated"] = False
    metrics["calibration_checkpoint_update_planned"] = calibration_planned
    report = render_markdown_report(metrics)
    _atomic_write_text(
        output / "metrics.json",
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write_text(output / "eval_report.md", report)
    if calibration_planned:
        calibration_text = threshold_file.read_text(encoding="utf-8")
        json.loads(calibration_text)
        _atomic_write_text(
            settings.checkpoints_dir / "calibration_thresholds.json",
            calibration_text,
        )
        metrics["calibration_checkpoint_updated"] = True
        # 阈值已更新后回写证据中的标记；此步失败时证据仍在且标注 planned。
        _atomic_write_text(
            output / "metrics.json",
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        )
    print(f"评测结果已保存到 {output.resolve()}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="新的评测目录，默认 reports/run-<UTC 时间>")
    parser.add_argument("--threads", type=int, default=2, help="PyTorch CPU 线程数")
    parser.add_argument(
        "--threshold-mode", choices=("fixed", "calibrated"), help="整段录音的判定策略"
    )
    parser.add_argument("--require-pretrained", action="store_true", help="必须加载两套 ONNX 模型")
    parser.add_argument("--skip-cli", action="store_true", help="只测 PyAV 解码路径")
    parser.add_argument("--audio-root", type=Path, help="真实公开音频片段根目录（FileSegment）")
    parser.add_argument(
        "--save-calibration",
        action="store_true",
        help="将本次校准集拟合的双阈值同步写入 checkpoints/calibration_thresholds.json",
    )
    metrics = run_all_evaluations(**vars(parser.parse_args()))
    print(render_markdown_report(metrics))


if __name__ == "__main__":
    main()
