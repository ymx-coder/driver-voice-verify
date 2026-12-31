"""训练导航播报过滤模型，可选训练本地演示编码器。

训练集用于梯度更新、类别均衡、频谱增强和白化统计。验证集用于选模
与选择播报阈值。声纹阈值在 run_eval.py 中单独用校准集确定。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from driver_voice_verify.config import get_settings  # noqa: E402
from driver_voice_verify.data import (  # noqa: E402
    LogMelFilterDataset,
    SpeakerLogMelDataset,
    build_balanced_sampler,
)
from driver_voice_verify.data.corpus import load_dataset  # noqa: E402
from driver_voice_verify.models import (  # noqa: E402
    CosineMarginClassifier,
    LightCAMPlusPlusEncoder,
    TinyAudioCNN,
    count_parameters,
    count_residual_blocks,
    save_fp32_checkpoint,
)
from driver_voice_verify.schemas import SegmentMetadata  # noqa: E402
from driver_voice_verify.verification import (  # noqa: E402
    build_driver_verification_pairs,
    compute_eer,
)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _seed_everything(seed: int) -> torch.Generator:
    """固定全部随机源并返回 DataLoader shuffle 专用 Generator，保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # 个别算子无确定性实现时不阻断训练，但 summary 会记录该状态。
    with contextlib.suppress(Exception):
        torch.use_deterministic_algorithms(True)
    return torch.Generator().manual_seed(seed)


def _recover_interrupted_publish(backup_dir: Path) -> None:
    journal = backup_dir / "publish_journal.json"
    if not journal.is_file():
        return
    try:
        entries = json.loads(journal.read_text(encoding="utf-8"))
    except ValueError:
        return
    for entry in entries:
        backup, target = Path(entry["backup"]), Path(entry["target"])
        if backup.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(backup, target)
    journal.unlink(missing_ok=True)


def _publish_staged_files(staged_files: list[tuple[Path, Path]], backup_dir: Path) -> None:
    """整组发布训练产物：先备份旧文件再逐个替换，任一步失败回滚到发布前状态。

    多文件无法单次 rename 原子切换，故用备份+回滚保证异常时不留新旧混合；
    进程被强杀的极端情况由 backup_dir 中的备份文件人工/下次运行恢复。
    """
    backup_dir.mkdir(parents=True, exist_ok=True)
    _recover_interrupted_publish(backup_dir)
    journal = backup_dir / "publish_journal.json"
    journal.write_text(
        json.dumps(
            [
                {"backup": str(backup_dir / dst.name), "target": str(dst)}
                for _src, dst in staged_files
                if dst.exists()
            ]
        ),
        encoding="utf-8",
    )
    backups: list[tuple[Path, Path]] = []  # (backup, target)
    published: list[Path] = []
    try:
        for src, dst in staged_files:
            if dst.exists():
                backup = backup_dir / dst.name
                # Register rollback paths before replace: an interruption
                # can be delivered immediately after a successful rename.
                backups.append((backup, dst))
                os.replace(dst, backup)
            published.append(dst)
            os.replace(src, dst)
    except BaseException:
        for dst in published:
            dst.unlink(missing_ok=True)
        for backup, dst in backups:
            if backup.exists():
                os.replace(backup, dst)
        journal.unlink(missing_ok=True)
        raise
    journal.unlink(missing_ok=True)
    for backup, _dst in backups:
        backup.unlink(missing_ok=True)


def _validate_hyper(epochs: int, batch_size: int, lr: float, seed: int) -> None:
    for name, value in (("epochs", epochs), ("batch_size", batch_size)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} 必须为正整数。")
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or not 0 < lr < 1:
        raise ValueError("lr 必须为 (0, 1) 内有限数值。")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**31:
        raise ValueError("seed 必须为 [0, 2^31) 整数。")


def _should_drop_last(dataset_size: int, batch_size: int) -> bool:
    """当存在超过一个批次且尾批仅余 1 条样本时丢弃尾批，避免 BatchNorm 统计退化。"""
    return dataset_size > batch_size and (dataset_size % batch_size == 1)


def train_tiny_audio_cnn(
    *,
    segments: list[SegmentMetadata],
    features: np.ndarray,
    checkpoint_path: Path,
    epochs: int = 6,
    batch_size: int = 128,
    lr: float = 2.0e-3,
    seed: int = 42,
) -> dict[str, object]:
    """训练含 8 个残差块的 TinyAudioCNN 导航播报过滤模型。"""
    _validate_hyper(epochs, batch_size, lr, seed)
    _seed_everything(seed)
    t0 = time.perf_counter()

    train_idx = [i for i, s in enumerate(segments) if s.split == "train"]
    val_idx = [i for i, s in enumerate(segments) if s.split == "val"]
    if not train_idx or not val_idx:
        raise ValueError("train 和 val 分组均不能为空，无法训练播报过滤模型。")

    train_x = features[train_idx]
    train_y = np.array([segments[i].is_natural_speech for i in train_idx], dtype=np.int64)
    val_x = features[val_idx]
    val_y = np.array([segments[i].is_natural_speech for i in val_idx], dtype=np.int64)

    if set(train_y.tolist()) != {0, 1}:
        raise ValueError("train 分组必须同时包含自然对话(1)和非目标导航(0)两类样本。")
    if set(val_y.tolist()) != {0, 1}:
        raise ValueError("val 分组必须同时包含自然对话(1)和非目标导航(0)两类样本。")

    # 仅对训练集做类别均衡采样与 SpecAugment 频谱增强
    train_ds = LogMelFilterDataset(train_x, train_y, augment=True, seed=seed)
    val_ds = LogMelFilterDataset(val_x, val_y, augment=False, seed=seed)
    sampler = build_balanced_sampler(train_y, seed=seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        drop_last=_should_drop_last(len(train_ds), batch_size),
    )
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0)

    model = TinyAudioCNN(dropout=0.30)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_score = -1.0
    best_val_thr = 0.50
    best_epoch = 0
    best_epoch_train_loss: float | None = None
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        n_batches = 0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        val_probs_list: list[float] = []
        val_trues: list[int] = []
        with torch.no_grad():
            for bx, by in val_loader:
                probs = model.predict_natural_speech_prob(bx)
                val_probs_list.extend(probs.tolist())
                val_trues.extend(by.tolist())

        vprob = np.array(val_probs_list)
        vt = np.array(val_trues)
        # 仅在验证集上搜索平衡准确率最优的过滤概率阈值（测试集完全不参与）
        ep_best_bal = -1.0
        ep_best_thr = 0.50
        ep_nat_rec = 0.0
        ep_flt_rec = 0.0
        for thr in np.linspace(0.30, 0.75, 19):
            vp = (vprob >= thr).astype(np.int64)
            nr = float(np.mean(vp[vt == 1] == 1))
            fr = float(np.mean(vp[vt == 0] == 0))
            bal = 0.5 * (nr + fr)
            if bal > ep_best_bal:
                ep_best_bal = bal
                ep_best_thr = float(thr)
                ep_nat_rec = nr
                ep_flt_rec = fr

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(total_loss / max(n_batches, 1), 4),
                "val_natural_recall": round(ep_nat_rec, 4),
                "val_nontarget_filter": round(ep_flt_rec, 4),
                "val_balanced_acc": round(ep_best_bal, 4),
                "val_best_threshold": round(ep_best_thr, 3),
            }
        )
        print(
            f"[TinyAudioCNN] epoch {epoch}/{epochs} | loss={total_loss / max(n_batches, 1):.4f} "
            f"| val_nat_recall={ep_nat_rec:.4f} | val_filter={ep_flt_rec:.4f} | thr={ep_best_thr:.2f}",
            flush=True,
        )
        if ep_best_bal > best_val_score:
            best_val_score = ep_best_bal
            best_val_thr = ep_best_thr
            best_epoch = epoch
            best_epoch_train_loss = round(total_loss / max(n_batches, 1), 4)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("未能产生有效的验证集最优权重，请检查输入数据与训练轮数。")
    model.load_state_dict(best_state)
    fp32_mb = save_fp32_checkpoint(model, checkpoint_path)
    return {
        "seed": seed,
        "residual_blocks": count_residual_blocks(model),
        "param_count": count_parameters(model),
        "fp32_checkpoint_mb": round(fp32_mb, 3),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "best_val_balanced_acc": round(best_val_score, 4),
        "checkpoint_epoch": best_epoch,
        "checkpoint_epoch_train_loss": best_epoch_train_loss,
        "checkpoint_selection": "best_val_balanced_acc_epoch",
        "val_tuned_filter_threshold": round(best_val_thr, 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def train_local_campp_encoder(
    *,
    segments: list[SegmentMetadata],
    features: np.ndarray,
    checkpoint_path: Path,
    epochs: int = 24,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    seed: int = 100,
) -> dict[str, object]:
    """仅使用训练集自然对话说话人训练本地 192 维声纹编码器，并仅在验证集上按 EER 选模。"""
    _validate_hyper(epochs, batch_size, lr, seed)
    shuffle_gen = _seed_everything(seed)
    t0 = time.perf_counter()

    # 严格仅取 train 集内的自然对话训练，val 集自然对话选模（cal/test 完全隔离）
    train_nat_idx = [
        i for i, s in enumerate(segments) if s.split == "train" and s.is_natural_speech == 1
    ]
    val_nat_idx = [
        i for i, s in enumerate(segments) if s.split == "val" and s.is_natural_speech == 1
    ]
    if not train_nat_idx or not val_nat_idx:
        raise ValueError("train 和 val 分组均必须包含自然对话样本，无法训练本地声纹编码器。")
    train_speakers = sorted({segments[i].speaker_id for i in train_nat_idx})
    if len(train_speakers) < 2:
        raise ValueError("train 分组至少需要 2 名自然对话说话人。")
    spk_to_id = {spk: idx for idx, spk in enumerate(train_speakers)}

    train_x = features[train_nat_idx]
    train_y = np.array([spk_to_id[segments[i].speaker_id] for i in train_nat_idx], dtype=np.int64)
    val_features = features[val_nat_idx]
    val_spks = [segments[i].speaker_id for i in val_nat_idx]
    val_roles = [segments[i].speaker_role for i in val_nat_idx]
    val_rec_ids = [segments[i].recording_id for i in val_nat_idx]
    val_source_hashes = [getattr(segments[i], "source_sha256", None) for i in val_nat_idx]

    ds = SpeakerLogMelDataset(train_x, train_y, augment=True, seed=seed)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        generator=shuffle_gen,
        num_workers=0,
        drop_last=_should_drop_last(len(ds), batch_size),
    )

    encoder = LightCAMPlusPlusEncoder(n_mels=features.shape[1], embedding_dim=192)
    head = CosineMarginClassifier(192, len(train_speakers), scale=22.0, margin=0.32)

    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()), lr=lr, weight_decay=2e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    last_loss = 0.0
    best_epoch = 0
    best_epoch_train_loss: float | None = None
    best_val_eer = 1.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        ds.set_epoch(epoch)
        encoder.train()
        head.train()
        running = 0.0
        steps = 0
        for bx, by in loader:
            optimizer.zero_grad()
            emb = encoder(bx)
            logits = head(emb, by)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            steps += 1
        scheduler.step()
        last_loss = running / max(steps, 1)

        if (epoch >= 8 and epoch % 2 == 0) or epoch == epochs:
            encoder.eval()
            with torch.no_grad():
                val_embs = np.concatenate(
                    [
                        encoder(
                            torch.from_numpy(
                                np.asarray(val_features[s : s + 128], dtype=np.float32)
                            ).unsqueeze(1)
                        ).cpu().numpy()
                        for s in range(0, len(val_features), 128)
                    ]
                ).astype(np.float32)
            scores, labels, _ = build_driver_verification_pairs(
                val_embs,
                val_spks,
                val_roles,
                enroll_utts_per_driver=4,
                recording_ids=val_rec_ids,
                source_sha256s=val_source_hashes if any(val_source_hashes) else None,
            )
            val_eer, _ = compute_eer(scores, labels)
            if val_eer < best_val_eer:
                best_val_eer = val_eer
                best_epoch = epoch
                best_epoch_train_loss = round(last_loss, 4)
                best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            print(
                f"[CAM++Local192] epoch {epoch}/{epochs} | loss={last_loss:.4f} | val_eer={val_eer * 100:.2f}%",
                flush=True,
            )
        elif epoch in (1, 4):
            print(f"[CAM++Local192] epoch {epoch}/{epochs} | loss={last_loss:.4f}", flush=True)

    if best_state is not None:
        encoder.load_state_dict(best_state)

    # 严格仅用训练集语音拟合均值与正则化 ZCA 白化矩阵，消除嵌入空间各向异性偏移
    encoder.eval()
    encoder.cohort_mean.zero_()
    encoder.whitening_matrix.copy_(torch.eye(192, dtype=torch.float32))
    with torch.no_grad():
        train_raw_embs: list[torch.Tensor] = []
        for start in range(0, len(train_x), 128):
            batch = torch.from_numpy(
                np.asarray(train_x[start : start + 128], dtype=np.float32)
            ).unsqueeze(1)
            train_raw_embs.append(encoder.raw_embedding(batch))
        raw_mat = torch.cat(train_raw_embs, dim=0).cpu().numpy().astype(np.float64)
        mu = raw_mat.mean(axis=0)
        centered = raw_mat - mu[None, :]
        cov = (centered.T @ centered) / max(len(centered), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        reg_scale = 0.15 * float(np.mean(eigvals))
        inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, 0.0) + max(reg_scale, 1e-6))
        whitening = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        encoder.cohort_mean.copy_(torch.from_numpy(mu.astype(np.float32)))
        encoder.whitening_matrix.copy_(torch.from_numpy(whitening.astype(np.float32)))

        # 白化后在验证集上重新复评 EER，真实记录白化前后的验证集指标差异
        post_val_embs = np.concatenate(
            [
                encoder(
                    torch.from_numpy(
                        np.asarray(val_features[s : s + 128], dtype=np.float32)
                    ).unsqueeze(1)
                ).cpu().numpy()
                for s in range(0, len(val_features), 128)
            ]
        ).astype(np.float32)
    post_scores, post_labels, _ = build_driver_verification_pairs(
        post_val_embs,
        val_spks,
        val_roles,
        enroll_utts_per_driver=4,
        recording_ids=val_rec_ids,
        source_sha256s=val_source_hashes if any(val_source_hashes) else None,
    )
    post_val_eer, _ = compute_eer(post_scores, post_labels)

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {k: v.detach().cpu().float() for k, v in encoder.state_dict().items()}, checkpoint_path
    )
    return {
        "seed": seed,
        "train_speakers_count": len(train_speakers),
        "train_utterances_count": len(train_nat_idx),
        "embedding_dim": 192,
        "final_train_loss": round(last_loss, 4),
        "checkpoint_epoch": best_epoch,
        "checkpoint_epoch_train_loss": best_epoch_train_loss,
        "checkpoint_selection": "best_val_eer_epoch_then_train_whitening",
        "final_train_loss_note": "最后一轮损失，不对应交付权重（权重为 val 最优轮+白化）。",
        "val_eer_before_whitening_pct": round(best_val_eer * 100.0, 3),
        "val_eer_after_whitening_pct": round(post_val_eer * 100.0, 3),
        "best_val_eer_pct": round(post_val_eer * 100.0, 3),
        "checkpoint_mb": round(checkpoint_path.stat().st_size / 1_000_000.0, 3),
        "checkpoint_sha256": _sha256_file(checkpoint_path),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 TinyAudioCNN 与本地 192 维声纹编码器")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--checkpoints-dir", type=Path, default=PROJECT_ROOT / "checkpoints")
    parser.add_argument("--filter-epochs", type=int, default=6)
    parser.add_argument("--speaker-epochs", type=int, default=24)
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="PyTorch CPU 线程数（固定默认值以保证可复现，不随机器 CPU 数变化）",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--speaker-only", action="store_true", help="只训练本地演示编码器")
    mode.add_argument(
        "--filter-only", action="store_true", help="仅训练播报过滤模型，适配预训练 CAM++"
    )
    args = parser.parse_args()
    if min(args.filter_epochs, args.speaker_epochs, args.threads) < 1:
        parser.error("训练轮数和线程数必须为正整数")

    torch.set_num_threads(args.threads)
    with contextlib.suppress(RuntimeError):
        torch.set_num_interop_threads(1)
    settings = get_settings()
    segments, features = load_dataset(args.data_dir)

    args.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    _recover_interrupted_publish(args.checkpoints_dir / ".publish_backup")
    summary_path = args.checkpoints_dir / "train_summary.json"
    existing_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    )
    data_fingerprints = {}
    for name in ("segments.jsonl", "features.npy", "segments_5973.jsonl", "features_5973.npy"):
        candidate = args.data_dir / name
        if candidate.is_file():
            data_fingerprints[name] = _sha256_file(candidate)
    summary: dict[str, object] = {
        **existing_summary,
        "reproducibility": {
            "torch_version": str(torch.__version__),
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "filter_seed": 42,
            "speaker_seed": 100,
            "data_dir": str(args.data_dir),
            "data_file_sha256": data_fingerprints,
            "segment_ids_sha256": hashlib.sha256(
                "\n".join(s.segment_id for s in segments).encode("utf-8")
            ).hexdigest(),
            "segment_count": len(segments),
        },
        "sample_rate": settings.sample_rate,
        "n_mels": settings.n_mels,
        "n_fft": settings.n_fft,
        "win_length": settings.win_length,
        "hop_length": settings.hop_length,
        "segment_seconds": settings.segment_seconds,
    }

    # 先在同目录临时 staging 目录完成全部权重保存与摘要校验，再统一原子发布，确保权重与阈值一致
    with tempfile.TemporaryDirectory(
        dir=args.checkpoints_dir, prefix=".train_staging_"
    ) as tmp_dir:
        staging = Path(tmp_dir)
        staged_files: list[tuple[Path, Path]] = []

        if not args.speaker_only:
            staged_filter = staging / "tiny_audio_cnn.pt"
            summary["tiny_audio_cnn"] = train_tiny_audio_cnn(
                segments=segments,
                features=features,
                checkpoint_path=staged_filter,
                epochs=args.filter_epochs,
            )
            staged_files.append((staged_filter, args.checkpoints_dir / "tiny_audio_cnn.pt"))
        if not args.filter_only:
            staged_campp = staging / "campp_local_192.pt"
            summary["campp_local_encoder"] = train_local_campp_encoder(
                segments=segments,
                features=features,
                checkpoint_path=staged_campp,
                epochs=args.speaker_epochs,
            )
            staged_files.append((staged_campp, args.checkpoints_dir / "campp_local_192.pt"))

        staged_summary = staging / "train_summary.json"
        serialized_summary = json.dumps(summary, ensure_ascii=False, indent=2)
        staged_summary.write_text(serialized_summary, encoding="utf-8")
        json.loads(staged_summary.read_text(encoding="utf-8"))
        staged_files.append((staged_summary, summary_path))

        _publish_staged_files(staged_files, args.checkpoints_dir / ".publish_backup")

    print(serialized_summary)


if __name__ == "__main__":
    main()
