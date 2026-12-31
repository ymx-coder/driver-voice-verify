"""Stage 4 测试：验证 5,973 片段规模、测试集约 1,000 片段以及说话人/录音零跨集泄漏。"""

from __future__ import annotations

from collections import Counter

from driver_voice_verify.data import (
    build_balanced_sampler,
    build_grouped_5973_dataset,
    verify_no_leakage,
)


def test_5973_grouped_split_has_zero_speaker_and_recording_leakage() -> None:
    segments, profiles = build_grouped_5973_dataset(master_seed=202603)
    summary = verify_no_leakage(segments)

    assert summary["total_segments"] == 5973
    assert summary["split_counts"]["test"] == 1000
    assert summary["speaker_leakage_pairs"] == 0
    assert summary["recording_leakage_pairs"] == 0
    assert len(profiles) == 150

    # 额外显式校验 train 与 test 零交集
    train_spks = {s.speaker_id for s in segments if s.split == "train"}
    val_spks = {s.speaker_id for s in segments if s.split == "val"}
    cal_spks = {s.speaker_id for s in segments if s.split == "cal"}
    test_spks = {s.speaker_id for s in segments if s.split == "test"}
    assert not (train_spks & test_spks)
    assert not (cal_spks & test_spks)
    assert not (val_spks & test_spks)
    assert not (train_spks & cal_spks)


def test_balanced_sampler_balances_imbalanced_train_labels() -> None:
    import numpy as np

    labels = np.array([1] * 700 + [0] * 300, dtype=np.int64)
    sampler = build_balanced_sampler(labels, seed=42)
    drawn = [int(labels[idx]) for idx in list(sampler)]
    counts = Counter(drawn)
    ratio = counts[0] / (counts[0] + counts[1])
    assert 0.44 <= ratio <= 0.56
