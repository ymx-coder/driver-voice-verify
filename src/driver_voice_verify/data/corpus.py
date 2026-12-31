"""训练和评测共用的数据入口，兼容归档合成数据和人工标注片段。行号始终与文件中的顺序一致。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from driver_voice_verify.audio.synth import SpeakerAcousticProfile, synthesize_segment_waveform
from driver_voice_verify.data.labeled import FileSegment
from driver_voice_verify.data.splitter import verify_no_leakage
from driver_voice_verify.schemas import SegmentMetadata


def load_dataset(data_dir: Path) -> tuple[list[SegmentMetadata], np.ndarray]:
    """载入元数据并只读映射频谱，训练时按 train/val 索引取样。"""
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
    verify_no_leakage(segments)
    features = np.load(features_path, mmap_mode="r", allow_pickle=False)
    if features.ndim != 3 or features.shape[0] != len(segments):
        raise ValueError("特征矩阵应为 [片段数, Mel 频带数, 帧数]，且行数与元数据一致。")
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
