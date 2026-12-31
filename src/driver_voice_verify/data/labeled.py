"""从人工标注中提取分类特征。原始录音留在调用者指定的目录内。"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pydantic import Field

from driver_voice_verify.audio.features import extract_log_mel
from driver_voice_verify.audio.ffmpeg_decoder import decode_audio_with_ffmpeg, validate_audio_path
from driver_voice_verify.data.splitter import verify_no_leakage
from driver_voice_verify.schemas import SegmentMetadata

SAMPLE_RATE = 16_000
REQUIRED = {"path", "speaker_id", "recording_id", "speaker_role", "split"}


class FileSegment(SegmentMetadata):
    """记录音频相对位置和内容指纹，不为人工标注虚构信噪比或合成种子。"""

    path: str
    start_sec: float = Field(default=0, ge=0, allow_inf_nan=False)
    end_sec: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    sha256: str = ""
    # 同一底音经过独立混音后会产生不同的 WAV，单独保存源文件指纹。
    source_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    snr_db: None = None
    seed: None = None


def read_annotations(manifest: Path) -> list[FileSegment]:
    """保留 CSV 顺序。每位司机最先出现的录音将用作注册材料。"""
    rows: list[FileSegment] = []
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not REQUIRED.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError("请检查 CSV 必填列和重复列名。")
        for line, raw in enumerate(reader, start=2):
            row = {k: (v or "").strip() for k, v in raw.items() if k is not None}
            if None in raw or not all(row[k] for k in REQUIRED):
                raise ValueError(f"CSV 第 {line} 行字段缺失或数量异常。")
            rows.append(
                FileSegment(
                    segment_id=f"ROW-{line}",
                    path=row["path"],
                    speaker_id=row["speaker_id"],
                    recording_id=row["recording_id"],
                    speaker_role=row["speaker_role"],
                    is_natural_speech=int(row["speaker_role"] != "nav_tts"),
                    split=row["split"],
                    start_sec=row.get("start_sec") or 0,
                    end_sec=row.get("end_sec") or None,
                    source_sha256=row.get("source_sha256") or None,
                )
            )
    verify_no_leakage(rows)
    for split in ("train", "val", "cal", "test"):
        group = [r for r in rows if r.split == split]
        if split != "cal" and {r.is_natural_speech for r in group} != {0, 1}:
            raise ValueError(f"{split} 必须同时包含自然对话和导航播报。")
        if split not in ("cal", "test"):
            continue
        first = {}
        for r in group:
            if r.speaker_role == "driver":
                first.setdefault(r.speaker_id, r.recording_id)
        registered = set(first.values())
        probes = {
            r.speaker_id for r in group if r.is_natural_speech and r.recording_id not in registered
        }
        if not first or not first.keys() <= probes or len(probes) < 2:
            raise ValueError(f"{split} 需要司机注册录音、独立同人探测录音和异人样本。")
    return rows


def iter_waveforms(
    rows: Iterable[FileSegment], audio_root: Path, *, importing: bool = False
) -> Iterator[np.ndarray]:
    """最多缓存一条原录音。按采样点切分，过滤器和声纹编码器使用完全相同的时间边界。"""
    root = audio_root.resolve(strict=True)
    files: dict[str, tuple[Path, str]] = {}
    ranges: dict[str, list[tuple[int, int]]] = defaultdict(list)
    previous = None
    for row in rows:
        rel = Path(row.path)
        if rel.anchor or ".." in rel.parts:
            raise ValueError(f"{row.segment_id} 需要相对路径。")
        path = (root / rel).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError(f"{row.segment_id} 路径超出音频目录。")
        if path != previous:
            validate_audio_path(path)
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            pcm = decode_audio_with_ffmpeg(path, sample_rate=SAMPLE_RATE)
            previous = path
        if files.setdefault(digest, (path, row.recording_id)) != (path, row.recording_id):
            raise ValueError(f"{row.segment_id} 音频重复或同一文件被赋予多个录音编号。")
        if not importing and row.sha256 != digest:
            raise ValueError(f"{row.segment_id} 的原始音频已改变，请重新导入。")
        left = round(row.start_sec * SAMPLE_RATE)
        right = round(row.end_sec * SAMPLE_RATE) if row.end_sec is not None else len(pcm)
        if right > len(pcm) or not 6400 <= right - left <= 48000:
            raise ValueError(f"{row.segment_id} 标注超界或片段长度不在 0.4 至 3 秒之间。")
        clip = pcm[left:right]
        if not np.isfinite(clip).all() or np.std(clip) < 1e-5:
            raise ValueError(f"{row.segment_id} 为空白或无效语音。")
        if importing:
            if any(left < b and right > a for a, b in ranges[digest]):
                raise ValueError(f"{row.segment_id} 与同一文件中其他片段重叠。")
            ranges[digest].append((left, right))
            row.duration_sec = len(clip) / SAMPLE_RATE
            row.sha256 = digest
            if row.source_sha256 is not None and row.source_sha256 != digest:
                # CSV 自报的源指纹无法核验与本文件的关系，填假哈希即可绕过
                # 同源泄漏检查；只接受与音频内容计算结果一致的声明。
                raise ValueError(
                    f"{row.segment_id} 声明的 source_sha256 与音频文件内容哈希不一致，"
                    "拒绝信任未核验的源指纹（请删除该列由导入时计算，或填文件本身的 SHA-256）。"
                )
            # 写入由音频内容计算的源文件 SHA-256 指纹，供防泄漏校验追踪同源复用
            row.source_sha256 = digest
        yield clip


def import_segments(manifest: Path, output_dir: Path) -> dict[str, object]:
    """先验证分组再解码；全部校验在 staging 内通过后才一次性发布到目标目录。

    校验（源指纹核验、泄漏检查、特征有限性、元数据回读）任一失败时目标目录
    保持为空，可修正后直接重导入，不会残留已发布的无效数据集。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError("导入需要空目录，已存在的数据不会被覆盖。")
    rows = read_annotations(manifest)
    # staging 与目标同父目录，保证发布是单次目录重命名而非逐文件搬移。
    with TemporaryDirectory(dir=output_dir.parent, prefix=".import_staging_") as temp:
        payload = Path(temp) / "payload"
        payload.mkdir()
        meta = payload / "segments.jsonl"
        features = payload / "features.npy"
        # 16 kHz，3 秒，400 点窗口、320 点帧移，与线上过滤器使用相同特征。
        matrix = np.lib.format.open_memmap(
            features, mode="w+", dtype=np.float16, shape=(len(rows), 64, 149)
        )
        try:
            for i, pcm in enumerate(iter_waveforms(rows, manifest.parent, importing=True)):
                matrix[i] = extract_log_mel(pcm)
        finally:
            del matrix
        meta.write_text(
            "".join(r.model_dump_json(exclude_none=True) + "\n" for r in rows), encoding="utf-8"
        )
        # 发布前在 staging 内完成全部校验：源指纹已由内容计算后重跑泄漏检查，
        # 并回读元数据与特征确认产物自洽。
        summary = verify_no_leakage(rows)
        reread = [
            FileSegment.model_validate_json(line)
            for line in meta.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(reread) != len(rows):
            raise ValueError("导入元数据回读条数不一致，已中止发布。")
        verify_no_leakage(reread)
        check = np.load(features, mmap_mode="r", allow_pickle=False)
        try:
            if check.shape != (len(rows), 64, 149) or not np.isfinite(check).all():
                raise ValueError("导入特征矩阵形状或有限值校验失败，已中止发布。")
        finally:
            del check
        # 单次重命名发布；失败时恢复空目标目录以便重导入。
        output_dir.rmdir()
        try:
            payload.rename(output_dir)
        except Exception:
            output_dir.mkdir(parents=True, exist_ok=True)
            raise
    return summary
