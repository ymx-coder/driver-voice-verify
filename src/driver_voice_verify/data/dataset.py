"""PyTorch 频谱数据集与训练集专属类别均衡采样器 / SpecAugment。"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from driver_voice_verify.audio.features import spec_augment


def _validate_features_labels(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    label_name: str,
    allowed: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """校验特征/标签契约：长度一致、标签为整数值，禁止浮点标签静默截断。"""
    feats = np.asarray(features)
    if feats.ndim < 2:
        raise ValueError(f"features 至少应为二维数组（样本数, ...），实际 ndim={feats.ndim}。")
    if any(dimension == 0 for dimension in feats.shape[1:]):
        raise ValueError("features cannot contain an empty feature dimension")
    if not np.issubdtype(feats.dtype, np.number) or np.issubdtype(
        feats.dtype, np.complexfloating
    ):
        raise ValueError(f"features 必须为实数数值类型，实际为 {feats.dtype}。")
    targets = _validate_label_array(labels, label_name=label_name)
    if len(feats) != len(targets):
        raise ValueError(f"features 与 {label_name} 长度不一致：{len(feats)} != {len(targets)}。")
    if len(targets) == 0:
        raise ValueError(f"features 与 {label_name} 不能为空。")
    if allowed is not None and not set(targets.tolist()) <= allowed:
        extra = sorted(set(targets.tolist()) - allowed)
        raise ValueError(f"{label_name} 只能取 {sorted(allowed)}，实际含 {extra}。")
    if allowed is None and int(targets.min()) < 0:
        raise ValueError(f"{label_name} 不得为负数。")
    # 分块校验有限值与 float32 溢出，不把 memmap 全量物化。
    for start in range(0, len(feats), 256):
        block = np.asarray(feats[start : start + 256], dtype=np.float64)
        if not np.isfinite(block).all() or np.any(np.abs(block) > np.finfo(np.float32).max):
            raise ValueError("features 含非有限值或超出 float32 范围。")
    return feats, targets


def _validate_label_array(labels: np.ndarray, *, label_name: str) -> np.ndarray:
    raw = np.asarray(labels)
    if raw.ndim != 1:
        raise ValueError(f"{label_name} 必须为一维数组，实际 shape={raw.shape}。")
    if raw.dtype == bool:
        raise ValueError(f"{label_name} 不得为布尔类型。")
    if np.issubdtype(raw.dtype, np.floating):
        if not np.isfinite(raw).all() or not np.all(raw == np.floor(raw)):
            raise ValueError(f"{label_name} 含非整数浮点值，拒绝静默截断。")
        if raw.size and (float(raw.max()) > 2**63 - 1 or float(raw.min()) < -(2**63)):
            raise ValueError(f"{label_name} 超出 int64 范围。")
    elif not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"{label_name} 必须为整数类型，实际为 {raw.dtype}。")
    return raw.astype(np.int64)


class _AugmentMixin:
    """增强随机性由 (seed, epoch, index) 决定，与调用顺序/worker 无关。"""

    _seed: int
    _augment: bool
    _epoch: int = 0

    def set_epoch(self, epoch: int) -> None:
        if isinstance(epoch, (bool, np.bool_)) or not isinstance(epoch, (int, np.integer)):
            raise TypeError("epoch must be an integer")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        self._epoch = int(epoch)

    def _generator_for(self, index: int) -> torch.Generator:
        derived = (
            (self._seed * 1_000_003)
            ^ ((self._epoch * 97_531) & 0x7FFF_FFFF)
            ^ ((index * 2_654_435_761) & 0x7FFF_FFFF)
        ) % (2**63)
        return torch.Generator().manual_seed(int(derived))

    @staticmethod
    def _check_index(index: int, length: int) -> int:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"数据集索引必须为整数，实际为 {type(index).__name__}。")
        idx = int(index)
        if idx < 0:
            idx += length
        if not 0 <= idx < length:
            raise IndexError(f"数据集索引越界：{index}（长度 {length}）。")
        return idx


class LogMelFilterDataset(_AugmentMixin, Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """用于导航播报过滤二分类（1=自然对话, 0=非目标导航播报）的 PyTorch Dataset。"""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        augment: bool = False,
        seed: int = 42,
    ) -> None:
        self._features, self._labels = _validate_features_labels(
            features, labels, label_name="labels", allowed={0, 1}
        )
        self._augment = augment
        self._seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return len(self._labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._check_index(index, len(self._labels))
        spec = torch.from_numpy(np.array(self._features[idx], dtype=np.float32)).unsqueeze(0)
        if self._augment:
            spec = spec_augment(spec, generator=self._generator_for(idx))
        label = torch.tensor(self._labels[idx], dtype=torch.long)
        return spec, label


class SpeakerLogMelDataset(_AugmentMixin, Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """仅在训练集自然对话说话人上训练本地 192 维声纹编码器的数据集。"""

    def __init__(
        self,
        features: np.ndarray,
        speaker_indices: np.ndarray,
        *,
        augment: bool = False,
        seed: int = 100,
    ) -> None:
        self._features, self._targets = _validate_features_labels(
            features, speaker_indices, label_name="speaker_indices"
        )
        self._augment = augment
        self._seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        return len(self._targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        idx = self._check_index(index, len(self._targets))
        spec = torch.from_numpy(np.array(self._features[idx], dtype=np.float32)).unsqueeze(0)
        if self._augment:
            spec = spec_augment(
                spec,
                num_freq_masks=1,
                freq_mask_param=5,
                num_time_masks=2,
                time_mask_param=14,
                noise_std=0.04,
                generator=self._generator_for(idx),
            )
        return spec, torch.tensor(self._targets[idx], dtype=torch.long)


def build_balanced_sampler(labels: np.ndarray, *, seed: int = 42) -> WeightedRandomSampler:
    """针对训练集构建类别均衡采样器（仅用于训练集，严禁用于验证/校准/测试集）。"""
    arr = _validate_label_array(labels, label_name="labels")
    if len(arr) == 0:
        raise ValueError("labels 不能为空。")
    if int(arr.min()) < 0:
        raise ValueError("labels 不得为负数。")
    if len(np.unique(arr)) < 2:
        raise ValueError("类别均衡采样至少需要两个类别。")
    classes, class_counts = np.unique(arr, return_counts=True)
    if not np.array_equal(classes, np.arange(len(classes))):
        raise ValueError("labels 类别编号不得有空缺（存在零样本类别）。")
    class_weights = 1.0 / class_counts.astype(np.float64)
    sample_weights = class_weights[arr]
    gen = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(arr),
        replacement=True,
        generator=gen,
    )
