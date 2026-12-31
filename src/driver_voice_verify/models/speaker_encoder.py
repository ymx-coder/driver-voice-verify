"""轻量 CAM++ 风格 192 维声纹编码器（用于离线无预训练权重时的本地训练回退后端）。

核心结构：
- 多尺度 1D TDNN 提取局部与跨帧频谱表征；
- Context-Aware Masking (CAM) 通道注意力门控融合全局上下文与局部帧特征；
- Temporal Statistics Pooling（均值 + 标准差）拼接长时频谱统计，
  映射至 192 维 L2 归一化声纹向量。
"""

from __future__ import annotations

import threading
import weakref
from typing import Self

import torch
import torch.nn as nn
import torch.nn.functional as F

# 每实例一把可重入锁（弱引用登记，不进 state_dict/pickle/deepcopy 路径）：
# raw_embedding 内部会临时切换 BatchNorm 的 train/eval，必须与并发前向和
# 外部 mode 切换互斥，否则一线程恢复 train() 时另一线程正在前向。
_LOCKS: weakref.WeakKeyDictionary[nn.Module, threading.RLock] = weakref.WeakKeyDictionary()
_LOCKS_GUARD = threading.Lock()


def _model_lock(model: nn.Module) -> threading.RLock:
    with _LOCKS_GUARD:
        lock = _LOCKS.get(model)
        if lock is None:
            lock = threading.RLock()
            _LOCKS[model] = lock
        return lock


class ContextAwareMaskBlock(nn.Module):
    """CAM 风格上下文门控残差块（局部卷积 + 全局池化门控掩码）。"""

    def __init__(self, channels: int, *, kernel_size: int = 3, dilation: int = 1) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(channels)
        self.cam_fc1 = nn.Linear(channels, channels // 2)
        self.cam_fc2 = nn.Linear(channels // 2, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        h = F.relu(self.bn(self.conv(x)))
        ctx = h.mean(dim=-1)  # 全局上下文 (B, C)
        gate = torch.sigmoid(self.cam_fc2(F.relu(self.cam_fc1(ctx)))).unsqueeze(-1)
        return F.relu(x + h * gate)


class LightCAMPlusPlusEncoder(nn.Module):
    """192 维 L2 归一化声纹向量编码器。"""

    def __init__(
        self,
        *,
        n_mels: int = 64,
        hidden_dim: int = 128,
        embedding_dim: int = 192,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.embedding_dim = embedding_dim

        self.in_proj = nn.Sequential(
            nn.Conv1d(n_mels, hidden_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.cam1 = ContextAwareMaskBlock(hidden_dim, kernel_size=3, dilation=1)
        self.cam2 = ContextAwareMaskBlock(hidden_dim, kernel_size=3, dilation=2)
        self.cam3 = ContextAwareMaskBlock(hidden_dim, kernel_size=3, dilation=3)

        # 融合 CAM 时序统计（2*hidden_dim）与原始 Mel 频率统计（2*n_mels）以稳定泛化到未见说话人
        pooled_dim = hidden_dim * 2 + n_mels * 2
        self.emb_proj = nn.Sequential(
            nn.Linear(pooled_dim, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, embedding_dim, bias=False),
            nn.BatchNorm1d(embedding_dim),
        )
        # 训练集队列均值与正则化 ZCA 白化矩阵（标准声纹后端归一化，仅由训练集统计，推理期消除锥形各向异性）
        self.register_buffer("cohort_mean", torch.zeros(embedding_dim, dtype=torch.float32))
        self.register_buffer("whitening_matrix", torch.eye(embedding_dim, dtype=torch.float32))

    def train(self, mode: bool = True) -> Self:
        with _model_lock(self):
            return super().train(mode)

    def raw_embedding(self, log_mel: torch.Tensor) -> torch.Tensor:
        """训练与白化统计共用一个前向过程，避免两处维护池化和投影逻辑。"""
        with _model_lock(self):
            return self._raw_embedding_locked(log_mel)

    def _raw_embedding_locked(self, log_mel: torch.Tensor) -> torch.Tensor:
        x = log_mel.squeeze(1) if log_mel.ndim == 4 else log_mel
        single_temporal = self.training and x.shape[0] == 1 and x.shape[-1] == 1
        single_batch = self.training and x.shape[0] == 1
        toggled_bn: list[nn.Module] = []
        if single_temporal:
            for mod in self.modules():
                if isinstance(mod, nn.BatchNorm1d) and mod.training:
                    mod.eval()
                    toggled_bn.append(mod)
        elif single_batch:
            # 2D 投影层中的 BatchNorm1d 在 batch==1 训练时会报方差自由度错误，临时使用运行统计量
            for mod in self.emb_proj.modules():
                if isinstance(mod, nn.BatchNorm1d) and mod.training:
                    mod.eval()
                    toggled_bn.append(mod)
        try:
            h = self.in_proj(x)
            h = self.cam1(h)
            h = self.cam2(h)
            h = self.cam3(h)

            h_mean = h.mean(dim=-1)
            h_std = h.std(dim=-1, unbiased=False).clamp_min(1e-5)
            raw_mean = x.mean(dim=-1)
            raw_std = x.std(dim=-1, unbiased=False).clamp_min(1e-5)
            stats = torch.cat([h_mean, h_std, raw_mean, raw_std], dim=1)
            return self.emb_proj(stats)
        finally:
            for mod in toggled_bn:
                mod.train()

    def forward(self, log_mel: torch.Tensor) -> torch.Tensor:
        """输入 (B, 1, F, T) 或 (B, F, T)，输出 L2 归一化的声纹向量。"""
        with _model_lock(self):
            emb = self.raw_embedding(log_mel)
            if not self.training:
                emb = (emb - self.cohort_mean) @ self.whitening_matrix
            return F.normalize(emb, p=2, dim=-1)


class CosineMarginClassifier(nn.Module):
    """余弦间隔分类头（AM-Softmax / CosFace），仅用于训练集说话人表征学习。"""

    def __init__(
        self,
        embedding_dim: int,
        num_speakers: int,
        *,
        scale: float = 18.0,
        margin: float = 0.25,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_speakers, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.weight, p=2, dim=-1)
        cosine = F.linear(embeddings, w)
        one_hot = F.one_hot(labels, num_classes=w.shape[0]).to(cosine.dtype)
        logits = (cosine - one_hot * self.margin) * self.scale
        return logits
