"""在独立合成读音上实测单条三秒 WAV 的 CPU 延迟，保留所有提前退出的样本。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import time
import wave
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "scripts", ROOT / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from driver_voice_verify.adapters import MockReviewLLMClient  # noqa: E402
from driver_voice_verify.config import get_settings  # noqa: E402
from driver_voice_verify.evaluation.recordings import _stats  # noqa: E402
from driver_voice_verify.evaluation.segments import FIXED_THRESHOLDS  # noqa: E402
from driver_voice_verify.verification import DriverVoiceVerificationPipeline, VoiceTemplateStore  # noqa: E402
from generate_speech_samples import RATE, SECONDS, speech_plan  # noqa: E402


def load_plan(folder: Path) -> tuple[dict[str, Path], list[tuple[str, Path]], dict[str, str]]:
    """按预定清单核对 WAV，拒绝删减、替换或重复的条目。每种音色另有独立注册句。"""
    manifest = json.loads((folder / "speech_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("path"), str) for row in manifest
    ):
        raise ValueError("无效的样本清单，请重新运行 generate_speech_samples.py。")
    by_name = {item["path"]: item for item in manifest}
    if len(manifest) != 102 or len(by_name) != 102:
        raise ValueError("需要 100 条测试样本和 2 条独立注册语音，文件名不可重复。")
    names = {loc: by_name.get(f"{loc}-reference.wav", {}).get("voice") for loc in ("zh", "en")}
    if not all(isinstance(name, str) for name in names.values()):
        raise ValueError("中文、英文注册样音的音色信息不完整。")
    seen = set()
    refs = {}
    batches = []
    for voice in speech_plan(names["zh"], names["en"]):
        locale = voice["locale"]
        batch = []
        for item in voice["items"]:
            path = folder / Path(item["filename"]).with_suffix(".wav")
            row = by_name.get(path.name, {})
            if any(
                row.get(k) != v
                for k, v in {
                    "locale": locale,
                    "voice": names[locale],
                    "text": item["text"],
                    "purpose": item["purpose"],
                }.items()
            ):
                raise ValueError(f"{path.name} 与预置语音清单不一致。")
            with wave.open(str(path), "rb") as stream:
                if (
                    stream.getnchannels(),
                    stream.getsampwidth(),
                    stream.getframerate(),
                    stream.getnframes(),
                ) != (1, 2, RATE, RATE * SECONDS):
                    raise ValueError(f"{path.name} 必须是 3 秒单声道 16 kHz PCM16。")
                pcm = stream.readframes(RATE * SECONDS)
            digest = hashlib.sha256(pcm).hexdigest()
            if (
                len(pcm) != RATE * SECONDS * 2
                or not any(pcm)
                or digest in seen
                or digest != row.get("pcm_sha256")
            ):
                raise ValueError(f"{path.name} 音频内容重复、无效或校验失败。")
            seen.add(digest)
            if item["purpose"] == "reference":
                refs[locale] = path
            else:
                batch.append((locale, path))
        batches.append(batch)
    # 交替使用两种音色，避免冷启动或 CPU 频率变化集中影响某一组。
    return refs, [item for pair in zip(*batches, strict=True) for item in pair], names


_MANIFEST_CACHE: dict[Path, tuple[int, int, object]] = {}


def _manifest_cache(folder: Path) -> object:
    path = folder / "speech_manifest.json"
    stat = path.stat()
    key = path.resolve()
    cached = _MANIFEST_CACHE.get(key)
    if cached is None or cached[:2] != (stat.st_mtime_ns, stat.st_size):
        data = json.loads(path.read_text(encoding="utf-8"))
        _MANIFEST_CACHE[key] = (stat.st_mtime_ns, stat.st_size, data)
        return data
    return cached[2]


def sample_composition(folder: Path) -> dict[str, Any]:
    """汇总延迟样本的截断/补静音构成；旧清单缺字段时按 original_seconds 推导并标注。"""
    manifest = _manifest_cache(folder)
    rows = [r for r in manifest if isinstance(r, dict) and r.get("purpose") == "benchmark"]
    truncated = padded = 0
    silence_seconds: list[float] = []
    derived = False
    def _seconds(value: object, default: float) -> float:
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("manifest 秒数字段必须为数值。")
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError("manifest 秒数字段必须为有限非负数值。")
        return result

    for row in rows:
        if "truncated" in row:
            if not isinstance(row["truncated"], bool):
                raise ValueError("manifest truncated 必须为布尔值。")
            truncated += int(row["truncated"])
            pad = _seconds(row.get("padded_silence_seconds"), 0.0)
        else:
            derived = True
            original = _seconds(row.get("original_seconds"), SECONDS)
            truncated += int(original > SECONDS)
            pad = max(0.0, SECONDS - original)
        padded += int(pad > 0)
        silence_seconds.append(pad)
    return {
        "benchmark_samples": len(rows),
        "truncated_samples": truncated,
        "padded_silence_samples": padded,
        "mean_padded_silence_seconds": (
            round(sum(silence_seconds) / len(silence_seconds), 4) if silence_seconds else None
        ),
        "max_padded_silence_seconds": round(max(silence_seconds), 4) if silence_seconds else None,
        "composition_derived_from_original_seconds": derived,
        "note": "样本统一为 3 秒：超长截尾、短句尾部补静音；补静音比例影响 VAD/过滤提前退出与延迟分位数。",
    }


def measure(
    pipeline: DriverVoiceVerificationPipeline, cases: list[tuple[str, Path]]
) -> dict[str, Any]:
    """每条都经过 FFmpeg 解码和 VAD，仅实际产生余弦分数的请求计入完整链路。"""
    warmups = min(5, len(cases))
    traces = []
    for index, (target, path) in enumerate(cases[:warmups] + cases):
        start = time.perf_counter_ns()
        response = pipeline.verify_segment_file(
            driver_id=target, audio_path=path, create_review_ticket=False, decoder_backend="pyav"
        )
        duration = (time.perf_counter_ns() - start) / 1e6
        if index >= warmups:
            traces.append(
                {
                    "sample": path.name,
                    "locale": target,
                    "duration_ms": round(duration, 6),
                    "compared": response.cosine_similarity is not None,
                    "decision": getattr(response, "decision", None),
                }
            )
    completed = [t for t in traces if t["compared"]]
    return {
        "warmups": warmups,
        "samples": len(traces),
        "completed": len(completed),
        "all_ms": _stats([t["duration_ms"] for t in traces]),
        "completed_ms": _stats([t["duration_ms"] for t in completed]),
        "completed_by_locale": dict(Counter(t["locale"] for t in completed)),
        "traces": traces,
    }


def report(metrics: dict[str, Any]) -> str:
    rows = []
    for label, count, stats in [
        ("所有请求", metrics["samples"], metrics["all_ms"]),
        ("完成声纹比对的请求", metrics["completed"], metrics["completed_ms"]),
    ]:
        vals = " | ".join(str(stats.get(q, "—")) for q in ("p50", "p95", "p99"))
        rows.append(f"| {label} | {count} | {vals} |")
    completed = metrics["completed_by_locale"]
    return "\n".join(
        [
            "# 三秒合成读音 · CPU 延迟",
            "",
            f"本次运行使用 {metrics['voices']['zh']} 和 {metrics['voices']['en']} 各 50 条不同语句，每种音色单独注册。"
            "过长录音截尾，短句补静音。样本独立于模型训练与阈值校准，仅用于测量耗时。",
            "",
            f"{metrics['cpu']}，PyTorch {metrics['torch_version']}，计算线程 {metrics['threads']}，ONNX Runtime 单线程。"
            f"并发 1，预热 {metrics['warmups']} 次。固定双阈值为 0.38 和 0.62，"
            f"播报过滤阈值为 {metrics.get('filter_threshold', '未记录')}。",
            "",
            (
                f"样本构成：{metrics.get('sample_composition', {}).get('benchmark_samples', metrics['samples'])} 条中"
                f"截断 {metrics.get('sample_composition', {}).get('truncated_samples', '未知')} 条、"
                f"尾部补静音 {metrics.get('sample_composition', {}).get('padded_silence_samples', '未知')} 条"
                f"（平均补静音 {metrics.get('sample_composition', {}).get('mean_padded_silence_seconds', '未知')} 秒）；"
                "补静音/截断会改变 VAD 与过滤的实际工作量，延迟分位数须结合此构成解读。"
            ),
            "",
            "从 PyAV 调用 FFmpeg 解码开始，计入 Silero VAD、TinyAudioCNN、通过过滤后的 CAM++ 提取、模板查询和余弦比对。"
            "计时止于本地函数返回，不含模型初始化、注册、网络或复核写入。",
            "",
            "| 计时范围 | 样本数 | P50 (ms) | P95 (ms) | P99 (ms) |",
            "|---|---:|---:|---:|---:|",
            *rows,
            "",
            f"两种音色中分别有 {completed.get('zh', 0)} 和 {completed.get('en', 0)} 条语音完成比对。"
            "未检出语音或被播报过滤的请求只计入首行。破折号表示没有可用样本。",
            "",
            "[查看逐条计时与模型信息](metrics.json)",
            "",
        ]
    )


def run(wav_dir: Path, output_dir: Path, threads: int) -> None:
    if threads < 1:
        raise ValueError("计算线程数须为正。")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("输出目录非空，请指定新的报告目录。")
    refs, cases, names = load_plan(wav_dir)
    torch.set_num_threads(threads)
    cfg = get_settings()
    if cfg.segment_seconds != SECONDS:
        raise ValueError("三秒基准要求 SEGMENT_SECONDS=3。")
    cfg.verify_reject_threshold, cfg.verify_accept_threshold = FIXED_THRESHOLDS
    # 强制本地 ONNX 路径，不向外部服务发送音频。临时模板库在本次评测后销毁。
    cfg.vad_mode = cfg.campp_mode = "onnx"
    with tempfile.TemporaryDirectory(prefix="speech-bench-") as tmp:
        pipeline = DriverVoiceVerificationPipeline(
            settings=cfg,
            store=VoiceTemplateStore(Path(tmp) / "refs.sqlite3"),
            review_llm=MockReviewLLMClient(),
            use_calibrated_thresholds=False,
        )
        if (pipeline.vad.mode, pipeline.campp.mode) != ("silero_onnx", "campp_onnx"):
            raise RuntimeError("必须加载 Silero VAD 和 CAM++ 的 ONNX 权重。")
        for target, path in refs.items():
            pipeline.enroll_driver_from_bytes(target, [(path.name, path.read_bytes())])
        metrics = measure(pipeline, cases)
        metrics.update(
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "scope": "synthetic_tts_latency_only",
                "cpu": platform.processor() or platform.machine(),
                "logical_cores": os.cpu_count(),
                "torch_version": str(torch.__version__),
                "threads": threads,
                "concurrency": 1,
                "duration_sec": SECONDS,
                "voices": names,
                "thresholds": FIXED_THRESHOLDS,
                "vad": pipeline.vad.mode,
                "encoder": pipeline.campp.encoder_id,
                "filter_threshold": cfg.filter_threshold,
                "sample_composition": sample_composition(wav_dir),
                "manifest_sha256": hashlib.sha256(
                    (wav_dir / "speech_manifest.json").read_bytes()
                ).hexdigest(),
            }
        )
    summary = report(metrics)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".speech_report_") as tmp:
        stage = Path(tmp) / "report"
        stage.mkdir()
        (stage / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (stage / "eval_report.md").write_text(summary, encoding="utf-8")
        # Rename the complete report directory. A nonempty destination must never be replaced.
        existed = output_dir.exists()
        if existed:
            if any(output_dir.iterdir()):
                raise FileExistsError("输出目录非空，请指定新的报告目录。")
            output_dir.rmdir()
        try:
            stage.rename(output_dir)
        except BaseException:
            if existed and not output_dir.exists():
                output_dir.mkdir()
            raise
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    run(**vars(parser.parse_args()))
