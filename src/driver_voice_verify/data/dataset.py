"""PyTorch 频谱数据集与训练集专属类别均衡采样器 / SpecAugment。"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from driver_voice_verify.audio.features import spec_augment


class LogMelFilterDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """用于导航播报过滤二分类（1=自然对话, 0=非目标导航播报）的 PyTorch Dataset。"""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self._features = np.asarray(features, dtype=np.float32)
        self._labels = np.asarray(labels, dtype=np.int64)
        self._augment = augment
        self._gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        spec = torch.from_numpy(self._features[index]).unsqueeze(0)  # (1, n_mels, T)
        if self._augment:
            spec = spec_augment(spec, generator=self._gen)
        label = torch.tensor(self._labels[index], dtype=torch.long)
        return spec, label


class SpeakerLogMelDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """仅在训练集自然对话说话人上训练本地 192 维声纹编码器的数据集。"""

    def __init__(
        self,
        features: np.ndarray,
        speaker_indices: np.ndarray,
        *,
        augment: bool = False,
        seed: int = 100,
    ) -> None:
        self._features = np.asarray(features, dtype=np.float32)
        self._targets = np.asarray(speaker_indices, dtype=np.int64)
        self._augment = augment
        self._gen = torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self._targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        spec = torch.from_numpy(self._features[index]).unsqueeze(0)
        if self._augment:
            spec = spec_augment(
                spec,
                num_freq_masks=1,
                freq_mask_param=5,
                num_time_masks=2,
                time_mask_param=14,
                noise_std=0.04,
                generator=self._gen,
            )
        return spec, torch.tensor(self._targets[index], dtype=torch.long)


def build_balanced_sampler(labels: np.ndarray, *, seed: int = 42) -> WeightedRandomSampler:
    """针对训练集构建类别均衡采样器（仅用于训练集，严禁用于验证/校准/测试集）。"""
    arr = np.asarray(labels, dtype=np.int64)
    class_counts = np.bincount(arr)
    class_weights = 1.0 / np.maximum(class_counts, 1).astype(np.float64)
    sample_weights = class_weights[arr]
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(arr),
        replacement=True,
        generator=gen,
    )
