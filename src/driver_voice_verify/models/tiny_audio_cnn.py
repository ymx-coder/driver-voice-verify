"""TinyAudioCNN：含 8 个残差块的轻量级音频分类网络（约 67 万参数，FP32 权重约 2.7 MB）。

用于区分车厢自然对话（含司机与乘客语音）与非目标语音（车载导航播报等）。
"""

from __future__ import annotations

import copy
import os
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Self

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


# 每实例一把可重入锁（弱引用登记，不进 state_dict/pickle/deepcopy 路径）：
# mode 切换（train/eval）与前向互斥，并发 predict 不会一线程恢复 train()
# 另一线程正在前向。RLock 允许 predict 内部嵌套 eval()/forward()。
class ReentrantRWLock:
    """可重入读写锁：eval 前向共享并行，train/mode 切换独占。"""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._readers: dict[int, int] = {}
        self._writer: int | None = None
        self._writer_count = 0
        self._waiting_writers = 0

    def acquire_read(self) -> None:
        me = threading.get_ident()
        with self._cond:
            while (
                self._writer is not None and self._writer != me
            ) or (self._waiting_writers > 0 and me not in self._readers and self._writer != me):
                self._cond.wait()
            self._readers[me] = self._readers.get(me, 0) + 1

    def release_read(self) -> None:
        me = threading.get_ident()
        with self._cond:
            count = self._readers.get(me, 0) - 1
            if count <= 0:
                self._readers.pop(me, None)
                self._cond.notify_all()
            else:
                self._readers[me] = count

    def acquire_write(self) -> None:
        me = threading.get_ident()
        with self._cond:
            if self._writer == me:
                self._writer_count += 1
                return
            self._waiting_writers += 1
            try:
                while self._writer is not None or any(
                    tid != me for tid in self._readers
                ):
                    self._cond.wait()
            finally:
                self._waiting_writers -= 1
            self._writer = me
            self._writer_count = 1

    def release_write(self) -> None:
        with self._cond:
            self._writer_count -= 1
            if self._writer_count <= 0:
                self._writer = None
                self._cond.notify_all()

    def read(self) -> _RWContext:
        return _RWContext(self, write=False)

    def write(self) -> _RWContext:
        return _RWContext(self, write=True)


class _RWContext:
    def __init__(self, lock: ReentrantRWLock, *, write: bool) -> None:
        self._lock = lock
        self._write = write

    def __enter__(self) -> None:
        if self._write:
            self._lock.acquire_write()
        else:
            self._lock.acquire_read()

    def __exit__(self, *exc: object) -> None:
        if self._write:
            self._lock.release_write()
        else:
            self._lock.release_read()

_LOCKS: weakref.WeakKeyDictionary[nn.Module, ReentrantRWLock] = weakref.WeakKeyDictionary()
_LOCKS_GUARD = threading.Lock()


def _model_lock(model: nn.Module) -> ReentrantRWLock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(model)
        if lock is None:
            lock = ReentrantRWLock()
            _LOCKS[model] = lock
        return lock


class ResidualBlock2D(nn.Module):
    """标准 2D 残差卷积块（Conv3x3-BN-ReLU-Conv3x3-BN + Shortcut）。"""

    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class TinyAudioCNN(nn.Module):
    """含 4 个阶段共 8 个残差块的轻量音频 CNN。

    默认通道配置 (24, 44, 76, 108)：
    - 残差块数量：严格 8 个（每个 stage 各 2 个 ResidualBlock2D）
    - 参数总量：约 67.3 万（672,922 params）
    - FP32 state_dict 体积：约 2.7 MB
    """

    def __init__(
        self,
        *,
        in_channels: int = 1,
        num_classes: int = 2,
        stage_channels: tuple[int, int, int, int] = (24, 44, 76, 108),
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError("in_channels 必须为正整数。")
        if num_classes < 2:
            raise ValueError("num_classes 必须至少为 2（需要包含自然对话与非目标类别）。")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout 必须属于 [0.0, 1.0)。")
        c1, c2, c3, c4 = stage_channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock2D(c1, c1, stride=1),
            ResidualBlock2D(c1, c1, stride=1),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock2D(c1, c2, stride=2),
            ResidualBlock2D(c2, c2, stride=1),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock2D(c2, c3, stride=2),
            ResidualBlock2D(c3, c3, stride=1),
        )
        self.stage4 = nn.Sequential(
            ResidualBlock2D(c3, c4, stride=2),
            ResidualBlock2D(c4, c4, stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.num_classes = num_classes
        self.classifier = nn.Linear(c4, num_classes)

    def train(self, mode: bool = True) -> Self:
        with _model_lock(self).write():
            return super().train(mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lock = _model_lock(self)
        if self.training:
            with lock.write():
                return self._forward_locked(x)
        with lock.read():
            if self.training:  # 等待期间被切到 train，升级独占重跑
                pass
            else:
                return self._forward_locked(x)
        with lock.write():
            return self._forward_locked(x)

    def _forward_locked(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        h = self.pool(h).flatten(1)
        h = self.dropout(h)
        return self.classifier(h)

    @torch.no_grad()
    def predict_natural_speech_prob(self, log_mel_tensor: torch.Tensor) -> torch.Tensor:
        """返回每个片段属于自然对话（class=1）的概率；推理期自动屏蔽 Dropout 干扰并恢复原状态。

        全程持锁：mode 切换与前向对并发线程原子可见。
        """
        if getattr(self, "num_classes", 2) != 2:
            raise ValueError("predict_natural_speech_prob 仅适用于二分类模型。")
        lock = _model_lock(self)
        ctx = lock.write() if any(m.training for m in self.modules()) else lock.read()
        with ctx:
            modes = [(module, module.training) for module in self.modules()]
            try:
                if any(training for _, training in modes):
                    self.eval()
                logits = self.forward(log_mel_tensor)
                probs = torch.softmax(logits, dim=-1)
                return probs[:, 1]
            finally:
                # Preserve mixed modes (e.g. BatchNorm kept in eval for
                # fine-tuning), not just the outer module's training flag.
                for module, training in modes:
                    module.training = training


def build_eval_inference_copy(model: TinyAudioCNN) -> TinyAudioCNN:
    """构造推理专用副本：折叠 Conv2d+BatchNorm2d 并切换 channels_last，保持原模型权重只读不变。"""
    fused = copy.deepcopy(model).eval()
    for module in fused.modules():
        if isinstance(module, nn.Sequential):
            layers = list(module)
            idx = 0
            while idx < len(layers) - 1:
                if isinstance(layers[idx], nn.Conv2d) and isinstance(
                    layers[idx + 1], nn.BatchNorm2d
                ):
                    module[idx] = fuse_conv_bn_eval(layers[idx], layers[idx + 1])
                    module[idx + 1] = nn.Identity()
                    idx += 2
                else:
                    idx += 1
        elif isinstance(module, ResidualBlock2D):
            if isinstance(module.conv1, nn.Conv2d) and isinstance(module.bn1, nn.BatchNorm2d):
                module.conv1 = fuse_conv_bn_eval(module.conv1, module.bn1)
                module.bn1 = nn.Identity()
            if isinstance(module.conv2, nn.Conv2d) and isinstance(module.bn2, nn.BatchNorm2d):
                module.conv2 = fuse_conv_bn_eval(module.conv2, module.bn2)
                module.bn2 = nn.Identity()
    return fused.to(memory_format=torch.channels_last).eval()


def count_residual_blocks(model: nn.Module) -> int:
    """统计模型中 ResidualBlock2D 实例数量。"""
    return sum(1 for m in model.modules() if isinstance(m, ResidualBlock2D))


def count_parameters(model: nn.Module, *, trainable_only: bool = True) -> int:
    """统计模型参数总数；默认仅统计可训练参数（requires_grad=True）。"""
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def save_fp32_checkpoint(model: TinyAudioCNN, path: Path) -> float:
    """以 FP32 权重保存 state_dict，并返回磁盘文件大小（MB，十进制 10^6 字节）。

    原子写：先写同目录临时文件并 fsync，再 os.replace 覆盖目标，崩溃不会
    留下损坏的半成品 checkpoint。整型/布尔 buffer（如 BN 的
    num_batches_tracked）保留原 dtype，只把浮点张量转 FP32。
    """
    if path.is_symlink():
        raise ValueError("checkpoint 目标路径不得为符号链接。")
    path.parent.mkdir(parents=True, exist_ok=True)
    fp32_state: dict[str, torch.Tensor] = {}
    with _model_lock(model).write():
        snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for key, value in snapshot.items():
        tensor = value.detach().cpu()
        if tensor.is_floating_point():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"权重 {key} 包含 NaN/Inf，拒绝保存损坏的 checkpoint。")
            tensor = tensor.float()
        fp32_state[key] = tensor.clone()
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as tmp:
            tmp_path = Path(tmp.name)
            torch.save(fp32_state, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return path.stat().st_size / 1_000_000.0
