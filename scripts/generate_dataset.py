"""生成 5,973 个防泄漏分组合成声学片段（Log-Mel 特征 + 合成 WAV 样本）。

运行方式：
    python scripts/generate_dataset.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from driver_voice_verify.audio import (  # noqa: E402
    extract_log_mel,
    synthesize_segment_waveform,
    write_wav_pcm16,
)
from driver_voice_verify.config import get_settings  # noqa: E402
from driver_voice_verify.data import build_grouped_5973_dataset, verify_no_leakage  # noqa: E402
from driver_voice_verify.data.corpus import (  # noqa: E402
    EXPECTED_FRAMES,
    EXPECTED_MEL_BANDS,
    restore_waveform,
)


def _check_output_dir_conflict(output_dir: Path, *, force: bool = False) -> None:
    """生成前校验目标目录：含标注/公开语料或无关文件时拒绝整目录替换。

    发布是整目录切换，误传 --output-dir 指向含重要文件的目录会把它们一并删掉；
    因此只要目录里存在本工具不生成的文件就拒绝，除非显式 force=True。
    """
    if not output_dir.exists():
        return
    if not output_dir.is_dir():
        raise FileExistsError(f"目标输出路径已存在且不是目录: {output_dir}")
    if force:
        return
    conflicts = [name for name in ("segments.jsonl", "features.npy") if (output_dir / name).exists()]
    if conflicts and not force:
        raise FileExistsError(
            f"目标目录 {output_dir} 包含人工标注或公开语料数据（{', '.join(conflicts)}），"
            "禁止混写合成数据集，请指定独立目录（例如 data/synthetic）。"
        )
    # 本工具自己生成的全部条目；目标目录含此集合之外的任何条目即视为无关文件。
    own_entries = {
        "segments_5973.jsonl",
        "features_5973.npy",
        "speakers.json",
        "sample_wavs_manifest.json",
        "dataset_summary.json",
        "sample_wavs",
    }
    foreign = sorted(entry.name for entry in output_dir.iterdir() if entry.name not in own_entries)
    sample_dir = output_dir / "sample_wavs"
    if sample_dir.exists():
        if not sample_dir.is_dir():
            foreign.append("sample_wavs")
        else:
            known = set()
            manifest = output_dir / "sample_wavs_manifest.json"
            try:
                content = json.loads(manifest.read_text(encoding="utf-8"))
                for key in ("benchmark_3s_wavs", "mixed_vad_eval_trips"):
                    known.update(Path(item["path"]).name for item in content[key])
            except (OSError, ValueError, KeyError, TypeError):
                # An incomplete or unreadable manifest cannot prove ownership.
                known = set()
            foreign.extend(
                f"sample_wavs/{entry.name}"
                for entry in sample_dir.iterdir()
                if not entry.is_file() or entry.name not in known
            )
    foreign.sort()
    if foreign and not force:
        raise FileExistsError(
            f"目标目录 {output_dir} 包含非本工具生成的文件（{', '.join(foreign[:10])}"
            f"{' 等' if len(foreign) > 10 else ''}），整目录替换会删除它们，已拒绝。"
            "请指定空目录/独立目录，或确认无误后加 --force。"
        )


def _atomic_publish_dir(staging_dir: Path, target_dir: Path, backup_root: Path, *, force: bool = False) -> None:
    """通过同父目录重命名实现目录级原子切换，失败时自动回滚既有目录。"""
    if not target_dir.exists():
        staging_dir.rename(target_dir)
        return
    if not any(target_dir.iterdir()):
        target_dir.rmdir()
        staging_dir.rename(target_dir)
        return
    backup_dir = backup_root / "previous_target"
    target_dir.rename(backup_dir)
    try:
        # rename 后复查：检查与发布之间放入的无关文件不得被整目录替换删除。
        _check_output_dir_conflict(backup_dir, force=force)
        staging_dir.rename(target_dir)
    except Exception:
        if not target_dir.exists() and backup_dir.exists():
            backup_dir.rename(target_dir)
        raise


def generate_dataset(
    output_dir: Path, *, master_seed: int = 202603, force: bool = False
) -> dict[str, object]:
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    _check_output_dir_conflict(output_dir, force=force)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    segments, profiles = build_grouped_5973_dataset(master_seed=master_seed)
    leakage_summary = verify_no_leakage(segments)

    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".synth_staging_") as tmp_root:
        tmp_root_path = Path(tmp_root)
        staging_dir = tmp_root_path / "payload"
        staging_dir.mkdir(parents=True, exist_ok=True)
        wav_dir = staging_dir / "sample_wavs"
        wav_dir.mkdir(parents=True, exist_ok=True)

        # 预分配 float16 特征矩阵（5973 x 64 x 149 ≈ 114 MB，快速高效）
        first_wav = restore_waveform(segments[0], profiles, sample_rate=settings.sample_rate)
        first_mel = extract_log_mel(
            first_wav,
            sample_rate=settings.sample_rate,
            n_fft=settings.n_fft,
            win_length=settings.win_length,
            hop_length=settings.hop_length,
            n_mels=settings.n_mels,
            target_samples=int(settings.sample_rate * settings.segment_seconds),
        )
        n_total = len(segments)
        if first_mel.shape != (EXPECTED_MEL_BANDS, EXPECTED_FRAMES):
            raise ValueError(
                f"合成数据集需使用 {EXPECTED_MEL_BANDS}x{EXPECTED_FRAMES} 特征，"
                f"当前声学配置产生 {first_mel.shape}，请恢复兼容配置。"
            )
        n_mels, n_frames = first_mel.shape
        features = np.empty((n_total, n_mels, n_frames), dtype=np.float16)
        features[0] = first_mel.astype(np.float16)

        target_samples = int(settings.sample_rate * settings.segment_seconds)
        # 导出 100 条合成 3 秒测试 WAV 样本，用于 CPU P50/P95/P99 耗时基准测试
        test_wav_indices = [idx for idx, s in enumerate(segments) if s.split == "test"][:100]
        test_wav_set = set(test_wav_indices)
        exported_test_wavs: list[dict[str, object]] = []

        def _build_one(idx: int) -> tuple[int, np.ndarray, np.ndarray | None]:
            seg = segments[idx]
            wav = restore_waveform(seg, profiles, sample_rate=settings.sample_rate)
            mel = extract_log_mel(
                wav,
                sample_rate=settings.sample_rate,
                n_fft=settings.n_fft,
                win_length=settings.win_length,
                hop_length=settings.hop_length,
                n_mels=settings.n_mels,
                target_samples=target_samples,
            )
            return idx, mel.astype(np.float16), (wav if idx in test_wav_set else None)

        workers = min(16, max(4, (os.cpu_count() or 4) // 2))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, mel_fp16, maybe_wav in pool.map(_build_one, range(1, n_total)):
                features[idx] = mel_fp16
                if maybe_wav is not None:
                    seg = segments[idx]
                    wav_path = wav_dir / f"{seg.segment_id}_{seg.speaker_role}.wav"
                    write_wav_pcm16(wav_path, maybe_wav, sample_rate=settings.sample_rate)
                    exported_test_wavs.append(
                        {
                            "path": wav_path.relative_to(staging_dir).as_posix(),
                            "segment_id": seg.segment_id,
                            "speaker_id": seg.speaker_id,
                            "speaker_role": seg.speaker_role,
                            "is_natural_speech": seg.is_natural_speech,
                        }
                    )

        if not np.isfinite(features).all():
            raise ValueError("生成的合成特征矩阵包含非有限值，已中止发布。")

        # 额外合成 20 条多段混合车厢录音 WAV（带真值起止时间与角色标签），用于端到端 VAD 切分评测
        test_drivers = sorted(
            {s.speaker_id for s in segments if s.split == "test" and s.speaker_role == "driver"}
        )
        test_passengers = sorted(
            {s.speaker_id for s in segments if s.split == "test" and s.speaker_role == "passenger"}
        )
        test_navs = sorted(
            {s.speaker_id for s in segments if s.split == "test" and s.speaker_role == "nav_tts"}
        )

        rng_mix = np.random.default_rng(master_seed + 888)
        mixed_trips_manifest: list[dict[str, object]] = []
        sr = settings.sample_rate
        for trip_idx in range(20):
            drv_id = test_drivers[trip_idx % len(test_drivers)]
            psg_id = test_passengers[trip_idx % len(test_passengers)]
            nav_id = test_navs[trip_idx % len(test_navs)]

            pieces: list[np.ndarray] = [np.zeros(int(0.45 * sr), dtype=np.float32)]
            cursor_sec = 0.45
            gt_intervals: list[dict[str, object]] = []
            # 每条录音包含 4 段交替语音：导航、司机、导航、乘客（或打乱顺序），中间隔 0.55–0.85s 车厢底噪静音
            turn_plan = [
                ("nav_tts", nav_id, 0),
                ("driver", drv_id, 1),
                ("nav_tts", nav_id, 0),
                ("passenger", psg_id, 1),
            ]
            rng_mix.shuffle(turn_plan)
            for seg_j, (role, spk_id, is_nat) in enumerate(turn_plan):
                dur = float(rng_mix.choice([2.4, 2.7, 3.0]))
                hard = bool(rng_mix.random() < 0.14)
                wav_seg = synthesize_segment_waveform(
                    profiles[spk_id],
                    segment_seed=master_seed + 90000 + trip_idx * 31 + seg_j * 7,
                    sample_rate=sr,
                    duration_sec=dur,
                    snr_db=float(rng_mix.uniform(9.0, 18.0)),
                    hard_case=hard,
                )
                start_s = round(cursor_sec, 3)
                end_s = round(cursor_sec + dur, 3)
                gt_intervals.append(
                    {
                        "start_sec": start_s,
                        "end_sec": end_s,
                        "speaker_id": spk_id,
                        "speaker_role": role,
                        "is_natural_speech": is_nat,
                    }
                )
                pieces.append(wav_seg)
                cursor_sec += dur
                gap = float(rng_mix.uniform(0.60, 0.90))
                # 极低幅车厢底噪作为静音间隙
                quiet_noise = rng_mix.normal(0.0, 0.004, size=int(gap * sr)).astype(np.float32)
                pieces.append(quiet_noise)
                cursor_sec += gap

            trip_wav = np.concatenate(pieces, axis=0)
            trip_path = wav_dir / f"mixed_trip_{trip_idx + 1:02d}.wav"
            write_wav_pcm16(trip_path, trip_wav, sample_rate=sr)
            mixed_trips_manifest.append(
                {
                    "path": trip_path.relative_to(staging_dir).as_posix(),
                    "target_driver_id": drv_id,
                    "passenger_id": psg_id,
                    "nav_id": nav_id,
                    "duration_sec": round(len(trip_wav) / float(sr), 3),
                    "ground_truth_intervals": gt_intervals,
                }
            )

        # 先在 staging 目录落盘全部元数据、说话人声学档案与 Log-Mel 特征
        with (staging_dir / "segments_5973.jsonl").open("w", encoding="utf-8") as fh:
            for seg in segments:
                fh.write(json.dumps(seg.model_dump(), ensure_ascii=False) + "\n")

        (staging_dir / "speakers.json").write_text(
            json.dumps(
                {k: dataclasses.asdict(v) for k, v in profiles.items()},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        (staging_dir / "sample_wavs_manifest.json").write_text(
            json.dumps(
                {
                    "benchmark_3s_wavs": exported_test_wavs,
                    "mixed_vad_eval_trips": mixed_trips_manifest,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        np.save(staging_dir / "features_5973.npy", features)

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            **leakage_summary,
            "feature_shape": list(features.shape),
            "feature_dtype": str(features.dtype),
            "exported_3s_benchmark_wavs": len(exported_test_wavs),
            "generation_seconds": elapsed,
        }
        (staging_dir / "dataset_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # 全部产物完整写完后再原子切换发布至目标目录
        _check_output_dir_conflict(output_dir, force=force)
        _atomic_publish_dir(staging_dir, output_dir, tmp_root_path, force=force)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 5,973 片段网约车声纹与导航播报合成数据集")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "synthetic")
    parser.add_argument("--seed", type=int, default=202603)
    parser.add_argument(
        "--force",
        action="store_true",
        help="目标目录含非本工具文件时仍整目录替换（会删除其中全部文件，慎用）",
    )
    args = parser.parse_args()
    summary = generate_dataset(args.output_dir, master_seed=args.seed, force=args.force)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
