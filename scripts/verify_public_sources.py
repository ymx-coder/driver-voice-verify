"""从缓存重放公开音频并逐条比对。只在输出目录写入证据，不修改数据和权重。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from driver_voice_verify.data.corpus import load_dataset  # noqa: E402
from driver_voice_verify.data.splitter import verify_no_leakage  # noqa: E402
from fetch_public_audio import (  # noqa: E402
    infer_nav_pool_sizes_from_segments,
    render_cached_dataset,
)


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_manifest(
    original: Path, rendered: Path, rows: dict[str, Any]
) -> tuple[dict[str, Any], int]:
    """用整段 WAV 哈希和事件边界核验底音来源，旧清单仅允许缺少事件片段编号。"""
    name = "sample_wavs_manifest.json"
    old, new = [json.loads((root / name).read_text("utf-8")) for root in (original, rendered)]
    if old["benchmark_3s_wavs"] != new["benchmark_3s_wavs"]:
        raise ValueError("三秒样本清单与重放不一致")
    for item in new["benchmark_3s_wavs"] + new["mixed_vad_eval_trips"]:
        if fingerprint(original / item["path"]) != fingerprint(rendered / item["path"]):
            raise ValueError(f"重放音频不一致 {item['path']}")
    count = 0
    for before, after in zip(old["mixed_vad_eval_trips"], new["mixed_vad_eval_trips"], strict=True):
        for event, replay in zip(
            before["ground_truth_intervals"], after["ground_truth_intervals"], strict=True
        ):
            sid = replay["segment_id"]
            row = rows[sid]
            if (row.split, row.speaker_id, row.speaker_role) != (
                "test",
                replay["speaker_id"],
                replay["speaker_role"],
            ):
                raise ValueError(f"行程引用错误的片段 {sid}")
            event.setdefault("segment_id", sid)
            count += 1
        if before != after:
            raise ValueError(f"行程标注不一致 {before['trip_id']}")
    return old, count


def _publish_evidence(stage: Path, output: Path, names: tuple[str, ...]) -> None:
    """把 staging 中的证据文件整组发布，任一失败删除已发布文件不留半套。"""
    published: list[Path] = []
    try:
        for name in names:
            target = output / name
            (stage / name).rename(target)
            published.append(target)
    except BaseException:
        # Interrupted publication must roll back partial output as well.
        for target in published:
            target.unlink(missing_ok=True)
        raise


def verify_replay(data_dir: Path, clips_root: Path, replay: Path, output: Path) -> dict[str, Any]:
    rendered = replay / "dataset"
    rows, features = load_dataset(data_dir)
    regenerated, regen_features = load_dataset(rendered)
    integrity = verify_no_leakage(regenerated)
    if not integrity["source_hashes_verified"]:
        raise ValueError("重放数据未包含源文件指纹")
    auditable = []
    for old, new in zip(rows, regenerated, strict=True):
        # 旧导航样本把同一底音分散到多个组，兼容旧编号，但仍逐条核验波形。
        ignored = {"source_sha256"}
        if old.speaker_role == "nav_tts" and old.source_sha256 is None:
            ignored.add("recording_id")
        if old.model_dump(exclude=ignored) != new.model_dump(exclude=ignored):
            raise ValueError(f"元数据或生成波形指纹不一致 {old.segment_id}")
        if old.source_sha256 and old.source_sha256 != new.source_sha256:
            raise ValueError(f"源文件指纹不一致 {old.segment_id}")
        if fingerprint(clips_root / new.path) != new.sha256:
            raise ValueError(f"已保存的片段与重放波形不一致 {old.segment_id}")
        auditable.append(f"{old.segment_id}\t{old.split}\t{new.source_sha256}\t{old.sha256}\n")

    # 底层 BLAS 并行度可能导致 FP16 舍入差异。WAV 必须字节完全一致，特征另报误差。
    if features.shape != regen_features.shape or features.dtype != regen_features.dtype:
        raise ValueError("特征矩阵形状或类型不一致")
    max_delta = 0.0
    identical = 0
    for i in range(0, len(rows), 64):
        x, y = features[i : i + 64], regen_features[i : i + 64]
        if not np.allclose(x, y, rtol=0.001, atol=1e-5):
            raise ValueError(f"重放特征误差超限，自第{i + 1}行起")
        identical += int(np.all(x == y, axis=(1, 2)).sum())
        max_delta = max(max_delta, float(np.max(np.abs(x - y))))
    manifest, events = check_manifest(data_dir, rendered, {r.segment_id: r for r in regenerated})
    by_split = {
        split: {
            "natural_sources": len(
                {r.source_sha256 for r in regenerated if r.split == split and r.is_natural_speech}
            ),
            "navigation_sources": len(
                {
                    r.source_sha256
                    for r in regenerated
                    if r.split == split and not r.is_natural_speech
                }
            ),
        }
        for split in integrity["split_counts"]
    }
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("证据输出目录非空，请指定空目录，已有报告将原样保留。")
    # 证据先全部写入 staging 并校验，再一次性发布；中途失败不留半套证据，
    # 输出目录保持为空可直接重跑（不再要求人工清理半成品）。
    with TemporaryDirectory(dir=output, prefix=".evidence_staging_") as staging:
        stage = Path(staging)
        traces = stage / "source_hashes.tsv"
        with traces.open("x", encoding="utf-8", newline="\n") as out:
            out.write("segment_id\tsplit\tsource_sha256\tclip_sha256\n")
            out.writelines(auditable)
        with (stage / "sample_wavs_manifest.json").open("x", encoding="utf-8") as out:
            json.dump(manifest, out, indent=2, ensure_ascii=False)
        summary = {
            "checked_at_utc": datetime.now(UTC).isoformat(),
            "scope": "Local source files, byte-identical WAV replay. No claim about original recording sessions.",
            "metadata_sha256": fingerprint(data_dir / "segments.jsonl"),
            "features_sha256": fingerprint(data_dir / "features.npy"),
            "source_hashes_tsv_sha256": fingerprint(traces),
            "replay_integrity": integrity,
            "unique_source_files": by_split,
            "identical_clip_wavs": len(rows),
            "identical_benchmark_wavs": len(manifest["benchmark_3s_wavs"]),
            "identical_trip_wavs": len(manifest["mixed_vad_eval_trips"]),
            "attributed_trip_events": events,
            "feature_rows_within_tolerance": len(rows),
            "feature_atol": 1e-5,
            "feature_rtol": 0.001,
            "identical_feature_rows": identical,
            "maximum_feature_difference": max_delta,
            # 与已交付 summary 同字段：重放生成的富化元数据（segments.jsonl）指纹。
            "enriched_metadata_sha256": fingerprint(rendered / "segments.jsonl"),
            "navigation_pool_sizes": infer_nav_pool_sizes_from_segments(
                data_dir / "segments.jsonl"
            ),
        }
        with (stage / "summary.json").open("x", encoding="utf-8") as out:
            json.dump(summary, out, indent=2, ensure_ascii=False)
        _publish_evidence(
            stage, output, ("source_hashes.tsv", "sample_wavs_manifest.json", "summary.json")
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--clips-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if any(args.output_dir.iterdir()):
        parser.error("请指定空输出目录，已有报告将原样保留。")
    with TemporaryDirectory(dir=args.output_dir.parent, prefix=".verify_replay_") as tmp:
        replay = Path(tmp)
        # 按已交付清单恢复底音池长重放，否则池长退回默认 8 条无法复现。
        pool_sizes = infer_nav_pool_sizes_from_segments(args.data_dir / "segments.jsonl")
        render_cached_dataset(
            args.raw_root, replay / "dataset", replay / "clips", pool_sizes=pool_sizes
        )
        print(verify_replay(args.data_dir, args.clips_root, replay, args.output_dir))


if __name__ == "__main__":
    main()
