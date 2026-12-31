"""训练和评测共用的数据入口，兼容归档合成数据和人工标注片段。行号始终与文件中的顺序一致。"""

from __future__ import annotations

import hashlib
import json
import posixpath
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np

from driver_voice_verify.audio.synth import SpeakerAcousticProfile, synthesize_segment_waveform
from driver_voice_verify.data.labeled import FileSegment
from driver_voice_verify.data.splitter import verify_no_leakage
from driver_voice_verify.schemas import SegmentMetadata

EXPECTED_MEL_BANDS = 64
EXPECTED_FRAMES = 149


def _normalized_path_key(path: str) -> str:
    """归一化路径别名：反斜杠、./、重复斜杠与 a/../a 等写法视为同一文件。"""
    normalized = posixpath.normpath(path.replace("\\", "/"))
    normalized = normalized.lstrip("./") if normalized.startswith("./") else normalized
    return unicodedata.normalize("NFC", normalized).casefold()


def _verify_no_overlapping_spans(segments: list[FileSegment]) -> None:
    """拒绝同文件（含路径别名/同内容哈希）切片区间重叠跨集，以及完全重复切片。

    end_sec=None 时以 start_sec+duration_sec 为等价终点，使 (0, None, dur=1)
    与 (0, 1) 被识别为同一 span。同一文件内容以 sha256 归组，路径改名也无法绕过。
    同源底音（source_sha256）跨集已由 verify_no_leakage 全量拒绝，此处不重复归组，
    以免同集内同底音的多次混音副本被误报为重复切片。
    """
    by_file: dict[str, list[tuple[float, float, str, str]]] = defaultdict(list)
    seen_exact: set[tuple[str, float, float]] = set()
    for seg in segments:
        start = float(seg.start_sec)
        end = float(seg.end_sec) if seg.end_sec is not None else start + float(seg.duration_sec)
        if end <= start:
            raise ValueError(f"片段 {seg.segment_id} 切片区间无效 [{start}, {end}]。")
        keys = {f"path:{_normalized_path_key(seg.path)}"}
        if seg.sha256:
            keys.add(f"sha256:{seg.sha256.lower()}")
        for key in keys:
            exact = (key, start, end)
            if exact in seen_exact:
                raise ValueError(
                    f"检测到重复的音频切片位置 ({seg.path}, {seg.start_sec}, {seg.end_sec})。"
                )
            seen_exact.add(exact)
            by_file[key].append((start, end, seg.split, seg.segment_id))
    for key, spans in by_file.items():
        splits_seen = {split for _, _, split, _ in spans}
        if len(splits_seen) > 1:
            raise ValueError(
                f"同一源文件跨集复用（{key.split(':', 1)[0]} 归组）：{sorted(splits_seen)}。"
            )
    for spans in by_file.values():
        # 按起点扫描，记录每个 split 已见的最大终点；与异 split 区间重叠即泄漏。
        furthest: dict[str, tuple[float, str]] = {}
        for start, end, split, seg_id in sorted(spans):
            for other_split, (other_end, other_id) in furthest.items():
                if other_split != split and start < other_end:
                    raise ValueError(
                        f"同一源文件重叠切片跨集泄漏：{other_id} ({other_split}) 与 "
                        f"{seg_id} ({split}) 区间重叠。"
                    )
            if split not in furthest or end > furthest[split][0]:
                furthest[split] = (end, seg_id)


def _verify_no_cross_split_duplicate_feature_rows(
    segments: list[SegmentMetadata], features: np.ndarray
) -> None:
    """features.npy 中逐字节相同的特征行不得出现在不同 split（复制行泄漏）。"""
    owner: dict[str, str] = {}
    for idx, seg in enumerate(segments):
        row = np.ascontiguousarray(features[idx], dtype=np.float32)
        row = np.where(row == 0, np.float32(0.0), row)  # -0.0 与 0.0 同行
        digest = hashlib.sha256(row.tobytes()).hexdigest()
        prev = owner.setdefault(digest, seg.split)
        if prev != seg.split:
            raise ValueError(
                f"特征行跨集重复：片段 {seg.segment_id} ({seg.split}) 与 {prev} 集特征行逐字节相同。"
            )


def load_dataset(data_dir: Path) -> tuple[list[SegmentMetadata], np.ndarray]:
    """载入元数据并只读映射频谱，校验形状、浮点类型、全量有限值及切片唯一性。"""
    labeled = (data_dir / "segments.jsonl").is_file()
    if labeled and (data_dir / "segments_5973.jsonl").exists():
        raise ValueError("人工标注与合成数据必须存放在不同目录。")
    meta = data_dir / ("segments.jsonl" if labeled else "segments_5973.jsonl")
    features_path = data_dir / ("features.npy" if labeled else "features_5973.npy")
    schema = FileSegment if labeled else SegmentMetadata
    if not meta.is_file() or not features_path.is_file():
        raise FileNotFoundError(f"{data_dir} 缺少元数据或特征文件，请先生成或导入片段。")
    segments = [
        schema.model_validate_json(line)
        for line in meta.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not segments:
        raise ValueError("元数据文件为空，未找到任何片段记录。")
    verify_no_leakage(segments)
    if labeled:
        _verify_no_overlapping_spans(segments)  # type: ignore[arg-type]
    features = np.load(features_path, mmap_mode="r", allow_pickle=False)
    try:
        if features.ndim != 3 or features.shape != (
            len(segments),
            EXPECTED_MEL_BANDS,
            EXPECTED_FRAMES,
        ):
            raise ValueError(
                f"特征矩阵形状必须为 ({len(segments)}, {EXPECTED_MEL_BANDS}, {EXPECTED_FRAMES})，"
                f"实际为 {features.shape}。"
            )
        if not np.issubdtype(features.dtype, np.floating):
            raise ValueError(f"特征矩阵必须为浮点类型，实际为 {features.dtype}。")
        # 按块检查全量有限值，避免一次性将大 memmap 全部载入内存，同时拒绝任意 NaN/Inf
        chunk_size = 256
        for start in range(0, len(segments), chunk_size):
            if not np.isfinite(features[start : start + chunk_size]).all():
                raise ValueError(f"特征矩阵自第 {start} 行起包含 NaN 或 Inf 非有限值。")
        _verify_no_cross_split_duplicate_feature_rows(segments, features)
        if {s.split for s in segments} != {"train", "val", "cal", "test"}:
            raise ValueError("数据集缺少 train、val、cal 或 test 分组。")
    except BaseException:
        # No mapping was returned to the caller. Release it even if the
        # validation exception is kept alive by logging or retry handling.
        if isinstance(features, np.memmap):
            features._mmap.close()
        del features
        raise
    return segments, features


def load_profiles(data_dir: Path) -> dict[str, SpeakerAcousticProfile]:
    profiles = json.loads((data_dir / "speakers.json").read_text(encoding="utf-8"))
    return {speaker_id: SpeakerAcousticProfile(**entry) for speaker_id, entry in profiles.items()}


def restore_waveform(
    segment: SegmentMetadata,
    profiles: dict[str, SpeakerAcousticProfile],
    *,
    sample_rate: int = 16000,
) -> np.ndarray:
    """从归档的音色参数和随机种子重建 PCM，供使用独立前端的声纹模型提取特征。"""
    profile = profiles[segment.speaker_id]
    if profile.speaker_id != segment.speaker_id or profile.role != segment.speaker_role:
        raise ValueError(f"音色档案与片段 {segment.segment_id} 不一致。")
    return synthesize_segment_waveform(
        profile,
        segment_seed=segment.seed,
        sample_rate=sample_rate,
        duration_sec=segment.duration_sec,
        snr_db=segment.snr_db,
        hard_case=segment.hard_case,
    )
