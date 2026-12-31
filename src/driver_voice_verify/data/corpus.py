"""训练和评测共用的数据入口，兼容归档合成数据和人工标注片段。行号始终与文件中的顺序一致。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from driver_voice_verify.audio.synth import SpeakerAcousticProfile, synthesize_segment_waveform
from driver_voice_verify.data.labeled import FileSegment
from driver_voice_verify.data.splitter import verify_no_leakage
from driver_voice_verify.schemas import SegmentMetadata

EXPECTED_MEL_BANDS = 64
EXPECTED_FRAMES = 149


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
        seen_spans: set[tuple[str, float, float | None]] = set()
        for seg in segments:
            assert isinstance(seg, FileSegment)
            span_key = (seg.path.replace("\\", "/"), float(seg.start_sec), seg.end_sec)
            if span_key in seen_spans:
                raise ValueError(
                    f"检测到重复的音频切片位置 ({seg.path}, {seg.start_sec}, {seg.end_sec})。"
                )
            seen_spans.add(span_key)
    features = np.load(features_path, mmap_mode="r", allow_pickle=False)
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
        block = features[start : start + chunk_size]
        if not np.isfinite(block).all():
            raise ValueError(f"特征矩阵自第 {start} 行起包含 NaN 或 Inf 非有限值。")
    if {s.split for s in segments} != {"train", "val", "cal", "test"}:
        raise ValueError("数据集缺少 train、val、cal 或 test 分组。")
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
