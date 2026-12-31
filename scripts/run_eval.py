"""在独立输出目录运行合成语料评测；始终报告固定阈值和校准阈值两组结果。"""

from __future__ import annotations

import argparse
import json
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
    adapters = (vad.mode, campp.mode)
    pretrained = adapters == ("silero_onnx", "campp_onnx")
    if require_pretrained and not pretrained:
        raise RuntimeError(f"严格模式要求 Silero VAD 和 CAM++ ONNX，实际适配器为 {adapters}")
    if any("fallback" in name for name in adapters) or campp.encoder_id.endswith(":untrained"):
        raise RuntimeError("评测要求指定模型和有效权重，请检查配置。")
    if campp.mode == "campp_endpoint":
        raise ValueError("本地 CPU 计时不支持远端声纹服务，请使用本地权重。")

    cal, test = calibrate_and_eval_speaker_verification(
        campp=campp,
        segments=segments,
        features=features,
        data_dir=settings.data_dir,
        audio_root=resolved_audio_root,
        thresholds_artifact_path=threshold_file,
    )
    if save_calibration:
        (settings.checkpoints_dir / "calibration_thresholds.json").write_text(
            threshold_file.read_text(encoding="utf-8"), encoding="utf-8"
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
        enroll_test_drivers(
            pipeline, manifest, segments, features, audio_root=resolved_audio_root
        )
        trips = eval_end_to_end_vad_trips(pipeline, manifest["mixed_vad_eval_trips"])
        latency = benchmark_3s_cpu_latency(
            pipeline, manifest["benchmark_3s_wavs"], skip_cli=skip_cli
        )
    if (vad.mode, campp.mode) != adapters:
        raise RuntimeError("评测期间模型发生降级，结果已作废。")

    is_public_audio = resolved_audio_root is not None
    metrics: dict[str, Any] = {
        "project": "driver-voice-verify",
        "evaluated_at_utc": started.isoformat(),
        "verification_mode": (
            "public_audio_onnx"
            if (pretrained and is_public_audio)
            else ("synthetic_onnx" if pretrained else "synthetic_partial_or_local")
        ),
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
    report = render_markdown_report(metrics)
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "eval_report.md").write_text(report, encoding="utf-8")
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
