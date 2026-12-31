"""QA-001 ~ QA-046 及工程与安全深度审计全量回归测试。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from driver_voice_verify.adapters.camplusplus import (  # noqa: E402
    CAMPlusPlusAdapter,
    EndpointCAMPlusPlusAdapter,
    LocalCAMPlusPlusMockAdapter,
    _unit_vector,
)
from driver_voice_verify.adapters.review_llm import (  # noqa: E402
    MockReviewLLMClient,
    OpenAICompatibleReviewLLMClient,
)
from driver_voice_verify.adapters.vad import OfflineAcousticVAD, create_vad_adapter  # noqa: E402
from driver_voice_verify.api import create_app  # noqa: E402
from driver_voice_verify.audio import (  # noqa: E402
    ALLOWED_AUDIO_SUFFIXES,
    build_mel_filterbank,
    build_speaker_profile,
    decode_audio_bytes,
    decode_audio_with_metadata,
    extract_log_mel,
    synthesize_segment_waveform,
    write_wav_pcm16,
)
from driver_voice_verify.audio.ffmpeg_decoder import _decode_with_ffmpeg_cli  # noqa: E402
from driver_voice_verify.audio.intervals import verification_windows  # noqa: E402
from driver_voice_verify.config import Settings  # noqa: E402
from driver_voice_verify.data.corpus import load_dataset  # noqa: E402
from driver_voice_verify.data.labeled import FileSegment, import_segments  # noqa: E402
from driver_voice_verify.evaluation.recordings import (  # noqa: E402
    benchmark_3s_cpu_latency,
    eval_end_to_end_vad_trips,
    load_manifest,
)
from driver_voice_verify.evaluation.report import render_markdown_report  # noqa: E402
from driver_voice_verify.exceptions import (  # noqa: E402
    AudioDecodeError,
    AudioValidationError,
    ModelLoadError,
)
from driver_voice_verify.models import (  # noqa: E402
    LightCAMPlusPlusEncoder,
    TinyAudioCNN,
    count_parameters,
)
from driver_voice_verify.schemas import SegmentMetadata, SpeechInterval  # noqa: E402
from driver_voice_verify.verification import (  # noqa: E402
    DriverVoiceVerificationPipeline,
    VoiceTemplateStore,
    build_driver_verification_pairs,
    evaluate_dual_thresholds,
    save_calibrated_thresholds,
)
from driver_voice_verify.verification.trip_review import (  # noqa: E402
    ReviewAction,
    ReviewConflict,
    TripReviews,
    summarize,
)


class _StubCAMPP(CAMPlusPlusAdapter):
    def __init__(self, vec: np.ndarray, *, encoder_id: str = "test_stub:v1") -> None:
        self.mode = "test_stub"
        self.embedding_dim = 192
        self.encoder_id = encoder_id
        self._vec = vec / np.linalg.norm(vec)

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        return self._vec.astype(np.float32)


class _PassFilter(TinyAudioCNN):
    def predict_natural_speech_prob(self, log_mel_tensor: torch.Tensor) -> torch.Tensor:
        return torch.full((log_mel_tensor.shape[0],), 0.95)


# =====================================================================
# A. 构建、打包、Makefile 与脚本（QA-001, 002, 005, 010, 012, 013, 014, 021, 022, 031）
# =====================================================================


def test_wheel_packages_static_index_html_and_pyproject_optional_deps(tmp_path: Path) -> None:
    """QA-005 & QA-012：构建真实 wheel 验证 index.html 已打包，且声明 public-data 可选依赖。"""
    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "public-data" in pyproject_text and "edge-tts" in pyproject_text
    assert 'driver_voice_verify = ["api/static/*.html"]' in pyproject_text

    # 在隔离副本中构建，避免陈旧 build/ 产物掩盖 package-data 损坏（第98条）
    import shutil as _shutil

    src_copy = tmp_path / "src_copy"
    _shutil.copytree(
        PROJECT_ROOT,
        src_copy,
        ignore=_shutil.ignore_patterns(
            "build", "dist", ".venv*", ".git", "__pycache__", "*.egg-info",
            "data", "reports", "checkpoints",
        ),
    )
    wheel_dir = tmp_path / "wheelhouse"
    wheel_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(wheel_dir),
            str(src_copy),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"wheel 构建失败: {proc.stderr}"
    wheels = list(wheel_dir.glob("driver_voice_verify-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
    assert "driver_voice_verify/api/static/index.html" in names


def test_makefile_and_readme_hardening() -> None:
    """QA-001, QA-002, QA-012, QA-021, QA-022：核查 Makefile 动态目录与 README 参数完整。"""
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "reports/public-audio-onnx-eval" not in makefile
    assert "OUTPUT_DIR ?=" in makefile
    assert "DATA_DIR ?= data/synthetic" in makefile
    assert '--output-dir "$(OUTPUT_DIR)"' in makefile
    assert '--output-dir "$(DATA_DIR)"' in makefile

    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "verify_public_sources.py" in readme
    assert "--raw-root" in readme and "--clips-root" in readme and "--output-dir" in readme
    assert "public-data" in readme
    assert ".cache/driver-voice-verify" in readme


def test_generate_dataset_conflict_guard_and_default_dir(tmp_path: Path) -> None:
    """QA-002：包含标注数据的目录禁止混写合成数据，且默认目录独立于 data/。"""
    import generate_dataset

    (tmp_path / "segments.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileExistsError, match="禁止混写合成数据集"):
        generate_dataset.generate_dataset(tmp_path)


def test_fetch_public_audio_cross_platform_cache_strict_nav_and_rollback(tmp_path: Path) -> None:
    """QA-010, QA-014, QA-022：跨平台缓存目录、导航 8 份底音严检、原子切换失败回滚。"""
    import fetch_public_audio

    expected_cache = Path.home() / ".cache" / "driver-voice-verify"
    assert expected_cache == fetch_public_audio.DEFAULT_CACHE_ROOT

    # 模拟缺失 1 份导航底音文件（仅放 7 份 nav_000..nav_006）
    raw_root = tmp_path / "raw"
    first_split = "train"
    first_voice = fetch_public_audio.SPLIT_SPECS[first_split]["nav_voices"][0]
    vdir = raw_root / "nav_tts" / first_split / first_voice
    vdir.mkdir(parents=True)
    for j in range(7):
        (vdir / f"nav_{j:03d}.mp3").write_bytes(b"X" * 3000)
    with pytest.raises(FileNotFoundError, match="nav_007.mp3"):
        fetch_public_audio.cached_navigation(raw_root)

    # 模拟原子发布中途失败回滚，既有快照保持完好
    staging = tmp_path / "staging"
    target = tmp_path / "target"
    backup = tmp_path / "backup"
    staging.mkdir()
    target.mkdir()
    (target / "a.txt").write_text("old-a", encoding="utf-8")
    (target / "b.txt").write_text("old-b", encoding="utf-8")
    (staging / "a.txt").write_text("new-a", encoding="utf-8")
    # 故意缺少 staging/b.txt 触发第二步替换失败
    with pytest.raises(FileNotFoundError):
        fetch_public_audio._swap_entries_atomically(staging, target, ["a.txt", "b.txt"], backup)
    assert (target / "a.txt").read_text(encoding="utf-8") == "old-a"
    assert (target / "b.txt").read_text(encoding="utf-8") == "old-b"


def test_generate_speech_samples_leaves_no_partial_files_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA-031：样本生成中途异常时，目标目录不残留任何半成品文件。"""
    import generate_speech_samples

    out_dir = tmp_path / "speech_out"
    monkeypatch.setattr(generate_speech_samples.shutil, "which", lambda _: "powershell.exe")
    monkeypatch.setattr(generate_speech_samples, "os", SimpleNamespace(name="nt"))

    def _fake_run(_cmd, *, cwd, **_kwargs):
        # 写入两条相同非零 PCM，触发重复音频异常
        pcm = b"\x01\x00" * (generate_speech_samples.RATE * 3)
        (type(tmp_path)(cwd) / "zh-reference.pcm").write_bytes(pcm)
        (type(tmp_path)(cwd) / "zh-001.pcm").write_bytes(pcm)

    monkeypatch.setattr(generate_speech_samples.subprocess, "run", _fake_run)
    with pytest.raises(ValueError, match="相同的 3 秒音频"):
        generate_speech_samples.generate(out_dir, zh_voice="ZH", en_voice="EN")
    assert not out_dir.exists() or not list(out_dir.iterdir())


def test_run_eval_calibration_update_gating(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QA-013：仅当全部评测成功且 targets_met=True 时才原子更新 checkpoints/calibration_thresholds.json。"""
    import run_eval

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    orig_cal = ckpt_dir / "calibration_thresholds.json"
    orig_cal.write_text('{"sentinel": "original"}', encoding="utf-8")
    filter_ckpt = ckpt_dir / "tiny_audio_cnn.pt"
    torch.save(TinyAudioCNN().state_dict(), filter_ckpt)

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cfg = Settings(
        _env_file=None,
        data_dir=data_dir,
        checkpoints_dir=ckpt_dir,
        reports_dir=tmp_path / "reports",
        filter_checkpoint_path=filter_ckpt,
    )
    monkeypatch.setattr(run_eval, "get_settings", lambda: cfg)
    monkeypatch.setattr(run_eval, "load_dataset", lambda _: ([], np.zeros((0, 64, 149), np.float32)))
    monkeypatch.setattr(
        run_eval,
        "load_manifest",
        lambda _d, _s: {"benchmark_3s_wavs": [], "mixed_vad_eval_trips": []},
    )
    monkeypatch.setattr(
        run_eval, "create_vad_adapter", lambda _s: SimpleNamespace(mode="offline_mock")
    )
    monkeypatch.setattr(
        run_eval,
        "create_campp_adapter",
        lambda _s: SimpleNamespace(
            mode="local_mock", encoder_id="local_mock:abc123", embedding_dim=192
        ),
    )

    def _fake_cal(*, thresholds_artifact_path: Path, **_kw):
        thresholds_artifact_path.write_text(
            json.dumps(
                {
                    "source_split": "cal",
                    "encoder_id": "local_mock:abc123",
                    "reject_threshold": 0.4,
                    "accept_threshold": 0.65,
                }
            ),
            encoding="utf-8",
        )
        cal = {
            "split": "cal",
            "pair_stats": {"same_pairs": 10, "diff_pairs": 100, "passenger_imposter_pairs": 50},
            "eer_pct": 1.0,
            "calibrated_operating_point": {
                "reject_threshold": 0.4,
                "accept_threshold": 0.65,
                "far_at_accept_pct": 5.0,
                "frr_at_reject_pct": 0.0,
                "manual_review_rate_pct": 10.0,
                "false_accepts": 5,
                "false_rejects": 0,
                "targets_met": False,
            },
            "fixed_reference_038_062": {
                "reject_threshold": 0.38,
                "accept_threshold": 0.62,
                "far_at_accept_pct": 5.0,
                "frr_at_reject_pct": 0.0,
                "manual_review_rate_pct": 10.0,
                "false_accepts": 5,
                "false_rejects": 0,
            },
        }
        import copy as _copy

        test = {
            **_copy.deepcopy(cal),
            "split": "test",
            "applied_calibrated_thresholds": cal["calibrated_operating_point"],
        }
        return cal, test

    monkeypatch.setattr(run_eval, "calibrate_and_eval_speaker_verification", _fake_cal)
    monkeypatch.setattr(
        run_eval,
        "eval_broadcast_filter_on_test",
        lambda *_a, **_k: {
            "threshold": 0.5,
            "natural_speech_recall_pct": 95.0,
            "nontarget_filter_rate_pct": 99.0,
            "natural_speech_precision_pct": 99.0,
            "confusion_matrix": {"tn": 99, "fp": 1, "fn": 5, "tp": 95},
        },
    )
    monkeypatch.setattr(run_eval, "enroll_test_drivers", lambda *_a, **_k: {})
    monkeypatch.setattr(
        run_eval,
        "eval_end_to_end_vad_trips",
        lambda *_a, **_k: {
            "trips_evaluated": 1,
            "applied_thresholds": {"reject": 0.4, "accept": 0.65},
            "counts": {
                "navigation_missed_by_vad": 0,
                "navigation_filtered_by_model": 0,
                "driver_hit_trips": 1,
                "trips_with_driver": 1,
                "passenger_hit_without_driver_hit_trips": 0,
            },
            "vad_speech_event_recall_pct": 100.0,
            "e2e_natural_speech_recall_pct": 100.0,
            "e2e_nontarget_filter_rate_pct": None,
            "any_match_trip_rate_pct": 100.0,
            "driver_hit_trip_rate_pct": 100.0,
            "driver_compared_false_reject_rate_pct": 0.0,
            "passenger_event_false_accept_rate_pct": 0.0,
            "passenger_compared_false_accept_rate_pct": 0.0,
        },
    )
    monkeypatch.setattr(
        run_eval,
        "benchmark_3s_cpu_latency",
        lambda *_a, **_k: {
            "cpu_model": "unit",
            "torch_version": "2.0",
            "torch_threads": 2,
            "warmups_per_backend": 1,
            "samples_benchmarked": 1,
            "pyav_ffmpeg_c_api_e2e_ms": {"p50": 10.0, "p95": 12.0, "p99": 12.0},
            "pyav_comparisons": {"completed": 1, "latency_ms": {"p95": 12.0}},
        },
    )
    monkeypatch.setattr(
        run_eval,
        "verify_no_leakage",
        lambda _s: {
            "total_segments": 4,
            "split_counts": {"train": 1, "val": 1, "cal": 1, "test": 1},
            "speaker_leakage_pairs": 0,
            "recording_leakage_pairs": 0,
        },
    )

    metrics = run_eval.run_all_evaluations(
        output_dir=tmp_path / "out_unmet", threshold_mode="calibrated", save_calibration=True
    )
    assert metrics["calibration_checkpoint_updated"] is False
    # 真实落盘：输出目录应有 metrics/report 文件且可解析（第100条）
    out_files = list((tmp_path / "out_unmet").rglob("*"))
    assert any(p.is_file() for p in out_files), "run_eval 未落盘任何文件"
    json_files = [p for p in out_files if p.suffix == ".json" and p.is_file()]
    for jf in json_files:
        json.loads(jf.read_text(encoding="utf-8"))
    # targets_met=False 时原有校准阈值文件不得被覆盖
    assert json.loads(orig_cal.read_text(encoding="utf-8")) == {"sentinel": "original"}

    # 当 targets_met=True 且全部评测成功时，应原子替换更新 calibration_thresholds.json
    def _fake_cal_met(*, thresholds_artifact_path: Path, **kw):
        cal, test = _fake_cal(thresholds_artifact_path=thresholds_artifact_path, **kw)
        cal["calibrated_operating_point"]["targets_met"] = True
        return cal, test

    monkeypatch.setattr(run_eval, "calibrate_and_eval_speaker_verification", _fake_cal_met)
    metrics_ok = run_eval.run_all_evaluations(
        output_dir=tmp_path / "out_met", threshold_mode="calibrated", save_calibration=True
    )
    assert metrics_ok["calibration_checkpoint_updated"] is True
    assert json.loads(orig_cal.read_text(encoding="utf-8"))["source_split"] == "cal"


# =====================================================================
# B. 数据契约、模型与训练稳定性（QA-006, 007, 011, 015, 040, 041; High #10-#12）
# =====================================================================


def _make_split_segments() -> list[SegmentMetadata]:
    segs: list[SegmentMetadata] = []
    for idx, split in enumerate(("train", "val", "cal", "test")):
        segs.append(
            SegmentMetadata(
                segment_id=f"S-{idx}",
                recording_id=f"R-{idx}",
                speaker_id=f"SPK-{idx}",
                speaker_role="driver",
                is_natural_speech=1,
                split=split,
                snr_db=15.0,
                seed=idx,
            )
        )
    return segs


def test_load_dataset_validates_shape_dtype_finite_and_duplicate_spans(tmp_path: Path) -> None:
    """QA-006, High #10-#11：校验特征形状 (N, 64, 149)、浮点类型、全量有限值及重复切片。"""
    segs = _make_split_segments()
    (tmp_path / "segments_5973.jsonl").write_text(
        "\n".join(s.model_dump_json() for s in segs), encoding="utf-8"
    )

    # 1. 错误形状
    np.save(tmp_path / "features_5973.npy", np.zeros((4, 32, 149), dtype=np.float32))
    with pytest.raises(ValueError, match="形状必须为"):
        load_dataset(tmp_path)

    # 2. 非浮点类型
    np.save(tmp_path / "features_5973.npy", np.zeros((4, 64, 149), dtype=np.int16))
    with pytest.raises(ValueError, match="浮点类型"):
        load_dataset(tmp_path)

    # 3. 尾行含 NaN
    arr = np.zeros((4, 64, 149), dtype=np.float32)
    arr[-1, 10, 10] = np.nan
    np.save(tmp_path / "features_5973.npy", arr)
    with pytest.raises(ValueError, match="NaN 或 Inf"):
        load_dataset(tmp_path)

    # 4. 重复 (path, start_sec, end_sec)
    labeled_dir = tmp_path / "labeled_dup"
    labeled_dir.mkdir()
    dup_rows = [
        FileSegment(
            segment_id=f"L-{i}",
            recording_id=f"LR-{i}",
            speaker_id=f"LS-{i}",
            speaker_role="driver",
            is_natural_speech=1,
            split=split,
            path="same.wav" if i < 2 else f"u-{i}.wav",
            start_sec=0.0,
            end_sec=1.0,
            sha256="a" * 64,
        )
        for i, split in enumerate(("train", "val", "cal", "test"))
    ]
    (labeled_dir / "segments.jsonl").write_text(
        "\n".join(r.model_dump_json(exclude_none=True) for r in dup_rows), encoding="utf-8"
    )
    np.save(labeled_dir / "features.npy", np.zeros((4, 64, 149), dtype=np.float16))
    with pytest.raises(ValueError, match="重复的音频切片位置"):
        load_dataset(labeled_dir)


def test_import_segments_populates_source_sha256(tmp_path: Path) -> None:
    """High #12：import_segments 自动计算并写入 source_sha256。"""
    import csv

    rows = []
    for split in ("train", "val", "cal", "test"):
        for role in ("driver", "driver", "passenger", "nav_tts"):
            n = len(rows)
            p = tmp_path / f"f{n}.wav"
            samples = np.sin(np.arange(16000) * (180 + n * 5) * 2 * np.pi / 16000).astype(
                np.float32
            )
            write_wav_pcm16(p, samples * 0.2, sample_rate=16000)
            rows.append(
                dict(
                    path=p.name,
                    recording_id=f"REC-{n}",
                    speaker_id=f"{role}-{split}",
                    speaker_role=role,
                    split=split,
                    start_sec="0.0",
                    end_sec="0.5",
                )
            )
    manifest = tmp_path / "labels.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    out_dir = tmp_path / "imported"
    summary = import_segments(manifest, out_dir)
    assert summary["source_hashes_verified"] == 16
    assert summary["source_cross_split_count"] == 0
    loaded, _ = load_dataset(out_dir)
    assert all(getattr(seg, "source_sha256", None) for seg in loaded)


def test_tiny_audio_cnn_and_light_campp_hardening() -> None:
    """QA-011, QA-040, Low #56：num_classes 校验、确定性 eval 预测、可训练参数计数与单样本 BN 不崩。"""
    with pytest.raises(ValueError, match="num_classes"):
        TinyAudioCNN(num_classes=1)

    model = TinyAudioCNN(dropout=0.5)
    model.train()
    x = torch.randn(4, 1, 64, 149)
    p1 = model.predict_natural_speech_prob(x)
    p2 = model.predict_natural_speech_prob(x)
    assert model.training is True
    assert torch.allclose(p1, p2)

    total_params = count_parameters(model, trainable_only=False)
    for param in model.stem.parameters():
        param.requires_grad = False
    trainable_params = count_parameters(model)
    assert trainable_params < total_params
    assert count_parameters(model, trainable_only=False) == total_params

    # LightCAMPlusPlusEncoder 在 train() 模式下 batch==1 不崩溃
    encoder = LightCAMPlusPlusEncoder(n_mels=64, embedding_dim=192)
    encoder.train()
    single = torch.randn(1, 1, 64, 149, requires_grad=True)
    emb = encoder(single)
    assert emb.shape == (1, 192)
    emb.sum().backward()


def test_train_models_single_class_error_and_whitening_metrics(tmp_path: Path) -> None:
    """QA-007, QA-011, QA-041：val 单类报可读 ValueError；本地编码器同时记录白化前后 EER。"""
    import train_models

    # 1. val 仅含单类 -> 清晰 ValueError
    segs = [
        SegmentMetadata(
            segment_id="T1",
            recording_id="RT1",
            speaker_id="ST1",
            speaker_role="driver",
            is_natural_speech=1,
            split="train",
            snr_db=15.0,
            seed=1,
        ),
        SegmentMetadata(
            segment_id="T2",
            recording_id="RT2",
            speaker_id="ST2",
            speaker_role="nav_tts",
            is_natural_speech=0,
            split="train",
            snr_db=15.0,
            seed=2,
        ),
        SegmentMetadata(
            segment_id="V1",
            recording_id="RV1",
            speaker_id="SV1",
            speaker_role="driver",
            is_natural_speech=1,
            split="val",
            snr_db=15.0,
            seed=3,
        ),
    ]
    feats = np.zeros((3, 64, 149), dtype=np.float32)
    with pytest.raises(ValueError, match="val 分组必须同时包含"):
        train_models.train_tiny_audio_cnn(
            segments=segs, features=feats, checkpoint_path=tmp_path / "f.pt", epochs=1
        )

    assert train_models._should_drop_last(65, 64) is True
    assert train_models._should_drop_last(64, 64) is False

    # 2. 本地编码器训练（刻意构造 5 条样本 + batch_size=4 触发尾批保护）并验证白化前后 EER
    rng = np.random.default_rng(7)
    spk_segs: list[SegmentMetadata] = []
    # train: 5 条（2 位说话人）
    for i in range(5):
        spk_segs.append(
            SegmentMetadata(
                segment_id=f"TR-{i}",
                recording_id=f"RTR-{i}",
                speaker_id=f"DRV-T-{i % 2}",
                speaker_role="driver",
                is_natural_speech=1,
                split="train",
                snr_db=15.0,
                seed=i,
            )
        )
    # val: 1 位司机在 2 个录音组 + 1 位乘客（保证可构造同/异人对）
    for i, (spk, role, rec) in enumerate(
        [
            ("DRV-V-1", "driver", "RV-1"),
            ("DRV-V-1", "driver", "RV-2"),
            ("PSG-V-1", "passenger", "RV-3"),
        ]
    ):
        spk_segs.append(
            SegmentMetadata(
                segment_id=f"VA-{i}",
                recording_id=rec,
                speaker_id=spk,
                speaker_role=role,
                is_natural_speech=1,
                split="val",
                snr_db=15.0,
                seed=100 + i,
            )
        )
    spk_feats = rng.normal(0.0, 1.0, size=(len(spk_segs), 64, 149)).astype(np.float32)
    res = train_models.train_local_campp_encoder(
        segments=spk_segs,
        features=spk_feats,
        checkpoint_path=tmp_path / "campp_local.pt",
        epochs=1,
        batch_size=4,
    )
    assert "val_eer_before_whitening_pct" in res
    assert "val_eer_after_whitening_pct" in res
    assert len(str(res["checkpoint_sha256"])) == 64


# =====================================================================
# C. 配置、音频解码、特征、VAD、CAM++ 与复核 LLM
# =====================================================================


def test_config_acoustic_bounds_and_corrupted_train_summary(tmp_path: Path) -> None:
    """QA-017, QA-034, High #4：配置声学参数校验、损坏 train_summary 容错、生产密钥隔离。"""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, n_fft=256, win_length=400)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, hop_length=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, segment_seconds=0.6, min_speech_seconds=0.7)

    # 损坏的 train_summary.json 不应崩溃，回退默认值 0.50
    ckpt = tmp_path / "tiny_audio_cnn.pt"
    (tmp_path / "train_summary.json").write_text("{broken json!!!", encoding="utf-8")
    cfg = Settings(_env_file=None, filter_checkpoint_path=ckpt)
    assert cfg.filter_threshold == 0.50

    # 生产环境禁止加密密钥与 API 令牌相同
    same_secret = "a" * 32
    with pytest.raises(ValidationError, match="TEMPLATE_ENCRYPTION_KEY"):
        Settings(
            _env_file=None,
            app_env="production",
            api_auth_token=same_secret,
            template_encryption_key=same_secret,
        )


def test_features_odd_nfft_and_synth_validation(tmp_path: Path) -> None:
    """QA-017, QA-033, QA-035, QA-036：奇数 n_fft Mel 频率栅格、单声道 WAV 校验与合成边界校验。"""
    with pytest.raises(ValueError, match="n_fft"):
        extract_log_mel(np.zeros(1600, dtype=np.float32), n_fft=256, win_length=400)

    # 奇数 n_fft=513 时，最高频率 bin 对应 512/513 * 8000 ≈ 7984.4 Hz（非 8000 Hz）
    fb_odd = build_mel_filterbank(sample_rate=16000, n_fft=513, n_mels=64)
    assert fb_odd.shape == (64, 257)
    # 若使用旧 linspace(0, 8000, 257) 最高 bin 落在 8000 Hz 会把 7600 Hz 以上的滤波器权重偏移
    freqs_true = np.fft.rfftfreq(513, d=1.0 / 16000)
    assert freqs_true[-1] < 8000.0
    assert fb_odd[-1, -1] == 0.0

    # write_wav_pcm16 拒绝二维数组
    stereo = np.zeros((1600, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="一维单声道"):
        write_wav_pcm16(tmp_path / "stereo.wav", stereo)

    # synthesize_segment_waveform 校验 sample_rate 和 duration_sec
    prof = build_speaker_profile("DRV-X", "driver", seed=1)
    with pytest.raises(ValueError, match="sample_rate"):
        synthesize_segment_waveform(prof, segment_seed=1, sample_rate=0)
    with pytest.raises(ValueError, match="duration_sec"):
        synthesize_segment_waveform(prof, segment_seed=1, duration_sec=0.0)
    with pytest.raises(ValueError, match="n_samples"):
        synthesize_segment_waveform(prof, segment_seed=1, sample_rate=10, duration_sec=0.01)


def test_ffmpeg_decoder_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """QA-018, QA-019, QA-026, QA-037, QA-044：移除 .pcm、OSError 转领域错、-map 0:a:0、回退元数据。"""
    assert ".pcm" not in ALLOWED_AUDIO_SUFFIXES

    wav_path = tmp_path / "ok.wav"
    t = np.linspace(0.0, 1.0, 16000, dtype=np.float32)
    write_wav_pcm16(wav_path, 0.3 * np.sin(2 * np.pi * 220 * t), sample_rate=16000)

    # 校验 CLI 传递 -map 0:a:0 且捕获 PermissionError 为 AudioDecodeError
    captured_cmd: list[str] = []

    def _raise_perm(cmd, **_kw):
        captured_cmd.extend(cmd)
        raise PermissionError("access denied")

    monkeypatch.setattr("driver_voice_verify.audio.ffmpeg_decoder.subprocess.Popen", _raise_perm)
    with pytest.raises(AudioDecodeError, match="启动 FFmpeg 子进程失败"):
        _decode_with_ffmpeg_cli(
            wav_path,
            sample_rate=16000,
            ffmpeg_bin="ffmpeg",
            max_duration_seconds=10.0,
            timeout_seconds=5.0,
        )
    assert "-map" in captured_cmd and "0:a:0" in captured_cmd

    # decode_audio_with_metadata 返回实际 decoder_used，支持禁用回退
    monkeypatch.undo()
    pcm, used = decode_audio_with_metadata(wav_path, backend="pyav")
    assert used == "pyav" and len(pcm) == 16000

    # 临时文件写入失败时确保清理
    created_tmps: list[Path] = []
    real_ntf = __import__("tempfile").NamedTemporaryFile

    class _FailWriteTmp:
        def __init__(self, **kw):
            self._inner = real_ntf(**kw)
            self.name = self._inner.name
            created_tmps.append(Path(self.name))

        def __enter__(self):
            self._inner.__enter__()
            return self

        def write(self, _data):
            raise OSError("disk full")

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

    monkeypatch.setattr("driver_voice_verify.audio.ffmpeg_decoder.tempfile.NamedTemporaryFile", _FailWriteTmp)
    with pytest.raises(OSError, match="disk full"):
        decode_audio_bytes(b"not-a-wav", filename="bad.wav", backend="ffmpeg_cli")
    assert created_tmps and not created_tmps[0].exists()


def test_offline_vad_preserves_336s_tail_and_production_blocks_energy_vad() -> None:
    """QA-016 & Med #21：3.36s 连续语音保留尾段交由 verification_windows 均分；生产禁能量 VAD。"""
    t = np.linspace(0.0, 3.36, int(round(3.36 * 16000)), dtype=np.float32)
    wav = 0.4 * np.sin(2.0 * np.pi * 240.0 * t)
    vad = OfflineAcousticVAD()
    intervals = vad.detect_speech(wav, sample_rate=16000)
    assert len(intervals) == 1
    assert intervals[0].end_sec >= 3.30
    windows = list(
        verification_windows(
            intervals, [], samples=len(wav), sample_rate=16000, min_seconds=0.4, max_seconds=3.0
        )
    )
    assert len(windows) == 2
    assert windows[-1][1] / 16000.0 >= 3.30

    prod_cfg = Settings(
        _env_file=None,
        app_env="production",
        api_auth_token="A9x!q2Wz9#Lm4$vN8@pR3&sT6*uY1^c",
        template_encryption_key="B7x!q2Wz9#Lm4$vN8@pR3&sT6*uY1^c",
        vad_mode="mock",
    )
    with pytest.raises(ModelLoadError, match="生产环境禁止降级"):
        create_vad_adapter(prod_cfg)


def test_campp_and_review_llm_isolation_and_recovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """High #5-#6, QA-020, Med #26-#33：形状校验、批量 NaN 校验、唯一未训练 ID、端点恢复与 LLM 按次归因。"""
    with pytest.raises(ModelLoadError, match="形状无效"):
        _unit_vector(np.ones((2, 96), dtype=np.float32))

    m1 = LocalCAMPlusPlusMockAdapter(checkpoint_path=None)
    m2 = LocalCAMPlusPlusMockAdapter(checkpoint_path=None)
    assert m1.encoder_id != m2.encoder_id
    assert m1.encoder_id.endswith(":untrained")

    bad_batch = np.zeros((2, 64, 149), dtype=np.float32)
    bad_batch[1, 0, 0] = np.nan
    with pytest.raises(ModelLoadError, match="非有限值"):
        m1.extract_batch(bad_batch)

    # EndpointCAMPlusPlusAdapter：先失败回退 -> 再恢复主模式 -> 锁定后再次失败禁止跨空间回退
    ep = EndpointCAMPlusPlusAdapter(
        endpoint_url="http://127.0.0.1:19999/embed",
        api_key="k",
        fallback=m1,
        timeout_seconds=0.2,
    )
    mel = np.zeros((64, 149), dtype=np.float32)
    _, mode_fb, enc_fb = ep.extract_embedding_with_meta(mel)
    assert mode_fb == "local_mock_fallback" and enc_fb == m1.encoder_id

    unit_emb = [1.0] + [0.0] * 191
    monkeypatch.setattr(
        "driver_voice_verify.adapters.camplusplus.post_json_limited",
        lambda *a, **kw: {"embedding": unit_emb},
    )
    _, mode_ok, enc_ok = ep.extract_embedding_with_meta(mel)
    assert mode_ok == "campp_endpoint" and enc_ok.startswith("campp_endpoint:")

    # 锁定远程坐标系后如果远程再次失败，必须报错阻止跨坐标系混算
    monkeypatch.setattr(
        "driver_voice_verify.adapters.camplusplus.post_json_limited",
        MagicMock(side_effect=RuntimeError("network down")),
    )
    with pytest.raises(ModelLoadError, match="禁止在同一实例中切换"):
        ep.extract_embedding_with_meta(mel)

    # ReviewLLM：空响应 -> mock_fallback；随后恢复 -> openai_compatible；且限制长度与 max_tokens
    llm = OpenAICompatibleReviewLLMClient(
        base_url="http://127.0.0.1:19999/v1",
        api_key="k",
        model="demo",
        max_tokens=120,
        max_chars=50,
    )
    captured_payloads: list[dict] = []

    def _post_empty(_url, *, payload, **_kw):
        captured_payloads.append(payload)
        return {"choices": [{"message": {"content": "   "}}]}

    monkeypatch.setattr(
        "driver_voice_verify.adapters.review_llm.post_json_limited", _post_empty
    )
    note1, src1 = llm.generate_review_note_with_source(
        driver_id="D1",
        cosine_similarity=0.5,
        natural_speech_prob=0.9,
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    assert src1 == "mock_fallback" and "严禁自动更新声纹模板" in note1
    assert captured_payloads[0]["max_tokens"] == 120

    def _post_long(_url, **_kw):
        return {"choices": [{"message": {"content": "人工复核要点" * 30}}]}

    monkeypatch.setattr(
        "driver_voice_verify.adapters.review_llm.post_json_limited", _post_long
    )
    note2, src2 = llm.generate_review_note_with_source(
        driver_id="D1",
        cosine_similarity=0.5,
        natural_speech_prob=0.9,
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    assert src2 == "openai_compatible" and len(note2) <= 50 and llm.mode == "openai_compatible"


# =====================================================================
# D. 校准、核验流水线、多窗口归因与评测报告（QA-008, 023~028, 030, 038, 039, 042）
# =====================================================================


def test_calibrator_atomic_save_source_sha_exclusion_and_breakdown(tmp_path: Path) -> None:
    """QA-038, QA-042, High #14-#16：原子保存校准文件、同源副本隔离与细粒度拆分统计。"""
    scores = np.array([0.8, 0.5, 0.7, 0.2, 0.55])
    labels = np.array([1, 1, 0, 0, 0])
    roles = ["driver", "driver", "passenger", "driver", "passenger"]
    res = evaluate_dual_thresholds(
        scores, labels, reject_threshold=0.38, accept_threshold=0.62, imposter_roles=roles
    )
    assert res.same_manual_review_rate_pct == 50.0
    assert res.diff_manual_review_rate_pct == pytest.approx(33.333, abs=1e-3)
    assert res.passenger_far_at_accept_pct == 50.0
    assert res.other_driver_far_at_accept_pct == 0.0

    cal_path = tmp_path / "cal.json"
    save_calibrated_thresholds(
        cal_path, reject_threshold=0.38, accept_threshold=0.62, cal_eval=res, encoder_id="enc1"
    )
    assert cal_path.is_file()
    assert not list(tmp_path.glob("*.tmp"))

    # 无司机样本应抛清晰 ValueError
    with pytest.raises(ValueError, match="未包含任何司机"):
        build_driver_verification_pairs(
            np.eye(2, 192, dtype=np.float32), ["P1", "P2"], ["passenger", "passenger"]
        )

    # 传入 source_sha256s 时，同源副本即使录音编号不同也会从探测池剔除
    vecs = np.zeros((4, 192), dtype=np.float32)
    vecs[:, :2] = [[1,0],[1,0],[1,0],[0,1]]
    s, y, meta = build_driver_verification_pairs(
        vecs,
        ["D1", "D1", "D1", "P1"],
        ["driver", "driver", "driver", "passenger"],
        enroll_utts_per_driver=1,
        recording_ids=["R1", "R2", "R3", "R4"],
        source_sha256s=["SRC_A", "SRC_A", "SRC_B", "SRC_C"],
    )
    # 索引 1 与注册段 0 同源 (SRC_A) 被排除，只剩索引 2 (SRC_B) 为同人探测、索引 3 为乘客异人
    assert meta["same_pairs"] == 1 and meta["diff_pairs"] == 1
    assert len(s) == 2 and list(y) == [1, 0]


def test_pipeline_nan_guard_atomic_tickets_and_verify_segment_file_default(tmp_path: Path) -> None:
    """QA-028, QA-039, Med #17-#18：NaN/2D 防护、中断零残留工单、verify_segment_file 默认不建单。"""
    base = np.zeros(192, dtype=np.float32)
    base[0] = 1.0
    ortho = np.zeros(192, dtype=np.float32)
    ortho[1] = 1.0
    mid_vec = 0.50 * base + np.sqrt(1.0 - 0.50**2) * ortho

    store = VoiceTemplateStore(tmp_path / "p.sqlite3")
    cfg = Settings(_env_file=None, store_db_path=tmp_path / "p.sqlite3")
    campp = _StubCAMPP(mid_vec)
    pipe = DriverVoiceVerificationPipeline(
        settings=cfg,
        filter_model=_PassFilter(),
        vad_adapter=OfflineAcousticVAD(),
        campp_adapter=campp,
        review_llm=MockReviewLLMClient(),
        store=store,
        use_calibrated_thresholds=False,
    )
    store.enroll_driver("D1", [base], encoder_id=campp.encoder_id)

    # 1. NaN 与二维波形被拒绝
    wav_nan = np.ones(16000, dtype=np.float32) * 0.2
    wav_nan[100] = np.nan
    with pytest.raises(AudioValidationError, match="NaN"):
        pipe.verify_segment_waveform(driver_id="D1", waveform=wav_nan)
    with pytest.raises(AudioValidationError, match="一维单声道"):
        pipe.verify_segment_waveform(driver_id="D1", waveform=np.ones((16000, 2), dtype=np.float32))

    # 2. verify_segment_file 默认不创建复核工单，显式 True 才建单
    drv = build_speaker_profile("D1", "driver", seed=9)
    wav = synthesize_segment_waveform(drv, segment_seed=10, duration_sec=2.0)
    wav_path = tmp_path / "clip.wav"
    write_wav_pcm16(wav_path, wav, sample_rate=16000)
    res_default = pipe.verify_segment_file(driver_id="D1", audio_path=wav_path)
    assert res_default.decision == "MANUAL_REVIEW" and res_default.review_ticket_id is None
    assert store.list_review_tickets() == []

    res_explicit = pipe.verify_segment_file(
        driver_id="D1", audio_path=wav_path, create_review_ticket=True
    )
    assert res_explicit.review_ticket_id is not None
    assert len(store.list_review_tickets()) == 1

    # 3. 多窗口核验若第 2 窗抛异常，第 1 窗工单不得残留在数据库中
    class _FailOnSecondCAMPP(CAMPlusPlusAdapter):
        def __init__(self) -> None:
            self.mode = "test_stub"
            self.encoder_id = campp.encoder_id
            self.calls = 0

        def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("boom on second window")
            return mid_vec.astype(np.float32)

    store2 = VoiceTemplateStore(tmp_path / "p2.sqlite3")
    store2.enroll_driver("D1", [base], encoder_id=campp.encoder_id)
    pipe2 = DriverVoiceVerificationPipeline(
        settings=Settings(_env_file=None, store_db_path=tmp_path / "p2.sqlite3"),
        filter_model=_PassFilter(),
        vad_adapter=SimpleNamespace(
            mode="stub",
            detect_speech=lambda _w, sample_rate=16000: [
                SpeechInterval(start_sec=0.0, end_sec=1.0),
                SpeechInterval(start_sec=1.5, end_sec=2.5),
            ],
        ),
        campp_adapter=_FailOnSecondCAMPP(),
        review_llm=MockReviewLLMClient(),
        store=store2,
        use_calibrated_thresholds=False,
    )
    long_wav = synthesize_segment_waveform(drv, segment_seed=11, duration_sec=3.0)
    with pytest.raises(RuntimeError, match="boom on second window"):
        pipe2._verify_recording("D1", long_wav, overlaps=[], create_review_ticket=True)
    assert store2.list_review_tickets() == []


def test_multi_window_union_attribution_manifest_and_benchmark_guards(tmp_path: Path) -> None:
    """QA-008, QA-023, QA-024, QA-025, QA-026, QA-030：并集归因、截断 WAV、区间校验与无导航报告。"""
    # 1. QA-008：3 秒事件被 3 个 1 秒窗口覆盖 -> 按并集 100% 检出且只计 1 次
    trip_wav = tmp_path / "trip.wav"
    trip_wav.write_bytes(b"placeholder")
    windows = [
        SimpleNamespace(
            start_sec=0.0,
            end_sec=1.0,
            decision="MANUAL_REVIEW",
            passed_broadcast_filter=True,
            cosine_similarity=0.5,
        ),
        SimpleNamespace(
            start_sec=1.0,
            end_sec=2.0,
            decision="ACCEPT_MATCH",
            passed_broadcast_filter=True,
            cosine_similarity=0.8,
        ),
        SimpleNamespace(
            start_sec=2.0,
            end_sec=3.0,
            decision="REJECT_MISMATCH",
            passed_broadcast_filter=True,
            cosine_similarity=0.2,
        ),
    ]
    pipe = SimpleNamespace(
        verify_recording_bytes=lambda **_: SimpleNamespace(
            segments=windows, overall_decision="ACCEPT_MATCH"
        ),
        thresholds_source="fixed",
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    trip_eval = eval_end_to_end_vad_trips(
        pipe,
        [
            {
                "path": trip_wav,
                "target_driver_id": "D1",
                "ground_truth_intervals": [
                    {
                        "start_sec": 0.0,
                        "end_sec": 3.0,
                        "speaker_id": "D1",
                        "speaker_role": "driver",
                        "is_natural_speech": 1,
                    }
                ],
            }
        ],
    )
    assert trip_eval["vad_speech_event_recall_pct"] == 100.0
    assert trip_eval["counts"]["driver_events"] == 1
    assert trip_eval["counts"]["driver_accepted"] == 1

    # 补充验证：两个重叠在同一 0.7s 处的窗口，并集仍仅 0.7s < 0.45*3s，不得误判检出
    dup_windows = [
        SimpleNamespace(
            start_sec=0.0,
            end_sec=0.7,
            decision="ACCEPT_MATCH",
            passed_broadcast_filter=True,
            cosine_similarity=0.8,
        ),
        SimpleNamespace(
            start_sec=0.0,
            end_sec=0.7,
            decision="ACCEPT_MATCH",
            passed_broadcast_filter=True,
            cosine_similarity=0.8,
        ),
    ]
    dup_pipe = SimpleNamespace(
        verify_recording_bytes=lambda **_: SimpleNamespace(
            segments=dup_windows, overall_decision="ACCEPT_MATCH"
        ),
        thresholds_source="fixed",
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    dup_eval = eval_end_to_end_vad_trips(
        dup_pipe,
        [
            {
                "path": trip_wav,
                "target_driver_id": "D1",
                "ground_truth_intervals": [
                    {
                        "start_sec": 0.0,
                        "end_sec": 3.0,
                        "speaker_id": "D1",
                        "speaker_role": "driver",
                        "is_natural_speech": 1,
                    }
                ],
            }
        ],
    )
    assert dup_eval["vad_speech_event_recall_pct"] == 0.0
    # QA-025：无导航事件时 counts 仍包含固定 schema 零值，渲染报告不报 KeyError
    assert trip_eval["counts"]["navigation_missed_by_vad"] == 0
    assert trip_eval["counts"]["navigation_filtered_by_model"] == 0
    rendered = render_markdown_report(
        {
            "evaluated_at_utc": "2026-12-31T00:00:00Z",
            "runtime": {"vad_mode": "silero_onnx", "encoder_id": "campp", "threshold_mode": "fixed"},
            "dataset_integrity": {
                "total_segments": 4,
                "split_counts": {"train": 1, "val": 1, "cal": 1, "test": 1},
                "speaker_leakage_pairs": 0,
                "recording_leakage_pairs": 0,
            },
            "model_footprint": {
                "residual_blocks": 8,
                "param_count": 672922,
                "fp32_checkpoint_mb": 2.7,
                "embedding_dim": 192,
            },
            "broadcast_filter_test": {
                "threshold": 0.5,
                "natural_speech_recall_pct": 100.0,
                "nontarget_filter_rate_pct": 100.0,
                "natural_speech_precision_pct": 100.0,
                "confusion_matrix": {"tn": 1, "fp": 0, "fn": 0, "tp": 1},
            },
            "calibration_verification": {
                "split": "cal",
                "pair_stats": {"same_pairs": 1, "diff_pairs": 1, "passenger_imposter_pairs": 1},
                "eer_pct": 0.0,
                "fixed_reference_038_062": {
                    "reject_threshold": 0.38,
                    "accept_threshold": 0.62,
                    "false_accepts": 0,
                    "far_at_accept_pct": 0.0,
                    "false_rejects": 0,
                    "frr_at_reject_pct": 0.0,
                    "manual_review_rate_pct": 0.0,
                },
                "calibrated_operating_point": {
                    "reject_threshold": 0.4,
                    "accept_threshold": 0.6,
                    "false_accepts": 0,
                    "far_at_accept_pct": 0.0,
                    "false_rejects": 0,
                    "frr_at_reject_pct": 0.0,
                    "manual_review_rate_pct": 0.0,
                    "targets_met": True,
                },
            },
            "test_speaker_verification": {
                "split": "test",
                "pair_stats": {"same_pairs": 1, "diff_pairs": 1, "passenger_imposter_pairs": 1},
                "eer_pct": 0.0,
                "fixed_reference_038_062": {
                    "reject_threshold": 0.38,
                    "accept_threshold": 0.62,
                    "false_accepts": 0,
                    "far_at_accept_pct": 0.0,
                    "false_rejects": 0,
                    "frr_at_reject_pct": 0.0,
                    "manual_review_rate_pct": 0.0,
                },
                "applied_calibrated_thresholds": {
                    "reject_threshold": 0.4,
                    "accept_threshold": 0.6,
                    "false_accepts": 0,
                    "far_at_accept_pct": 0.0,
                    "false_rejects": 0,
                    "frr_at_reject_pct": 0.0,
                    "manual_review_rate_pct": 0.0,
                },
            },
            "end_to_end_vad_trips_test": trip_eval,
            "latency_benchmark_3s_cpu": {
                "cpu_model": "unit",
                "torch_version": "2.0",
                "torch_threads": 2,
                "warmups_per_backend": 1,
                "samples_benchmarked": 1,
                "pyav_ffmpeg_c_api_e2e_ms": {"p50": 10.0, "p95": 12.0, "p99": 12.0},
                "pyav_comparisons": {"completed": 1, "latency_ms": {"p95": 12.0}},
            },
        }
    )
    assert "0 个导航事件未被 VAD 检出" in rendered

    # 2. QA-024 & QA-026：benchmark 无 driver 样本抛可读 ValueError，并记录 decoder_fallbacks
    with pytest.raises(ValueError, match="driver"):
        benchmark_3s_cpu_latency(
            SimpleNamespace(), [{"speaker_role": "passenger", "speaker_id": "P", "path": "a.wav"}], skip_cli=True
        )

    fb_pipe = SimpleNamespace(
        last_decoder_used="ffmpeg_cli",
        verify_segment_file=lambda **_kw: SimpleNamespace(
            decision="ACCEPT_MATCH", cosine_similarity=0.8
        ),
    )
    bench = benchmark_3s_cpu_latency(
        fb_pipe, [{"speaker_role": "driver", "speaker_id": "D", "path": "a.wav"}], skip_cli=True
    )
    assert bench["decoder_fallbacks"] == 1
    assert bench["pyav_comparisons"]["decoder_fallbacks"] == 1

    # 3. QA-023 & QA-030：load_manifest 捕获截断 WAV 与非法 ground_truth_intervals
    mdir = tmp_path / "manifest_check"
    mdir.mkdir()
    bench_wav = mdir / "b3.wav"
    write_wav_pcm16(bench_wav, np.zeros(48000, dtype=np.float32), sample_rate=16000)
    # 截断 WAV 尾部字节（WAV 头仍声明 48000 帧但实际字节不足）
    raw_bytes = bench_wav.read_bytes()
    bench_wav.write_bytes(raw_bytes[:-200])
    good_trip = mdir / "t.wav"
    write_wav_pcm16(good_trip, np.zeros(48000, dtype=np.float32), sample_rate=16000)
    seg = SegmentMetadata(
        segment_id="TS-1",
        recording_id="TR-1",
        speaker_id="TD-1",
        speaker_role="driver",
        is_natural_speech=1,
        split="test",
        snr_db=15.0,
        seed=1,
    )
    (mdir / "sample_wavs_manifest.json").write_text(
        json.dumps(
            {
                "benchmark_3s_wavs": [
                    {
                        "path": "b3.wav",
                        "segment_id": "TS-1",
                        "speaker_id": "TD-1",
                        "speaker_role": "driver",
                    }
                ],
                "mixed_vad_eval_trips": [
                    {
                        "path": "t.wav",
                        "target_driver_id": "TD-1",
                        "ground_truth_intervals": [
                            {
                                "start_sec": 0.0,
                                "end_sec": 2.0,
                                "speaker_id": "TD-1",
                                "speaker_role": "driver",
                                "is_natural_speech": 1,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="截断或损坏"):
        load_manifest(mdir, [seg])

    # 修复 bench_wav 后注入越界时间区间
    write_wav_pcm16(bench_wav, np.zeros(48000, dtype=np.float32), sample_rate=16000)
    (mdir / "sample_wavs_manifest.json").write_text(
        json.dumps(
            {
                "benchmark_3s_wavs": [
                    {
                        "path": "b3.wav",
                        "segment_id": "TS-1",
                        "speaker_id": "TD-1",
                        "speaker_role": "driver",
                    }
                ],
                "mixed_vad_eval_trips": [
                    {
                        "path": "t.wav",
                        "target_driver_id": "TD-1",
                        "ground_truth_intervals": [
                            {
                                "start_sec": 0.0,
                                "end_sec": 9.0,
                                "speaker_id": "TD-1",
                                "speaker_role": "driver",
                                "is_natural_speech": 1,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="越界或无序"):
        load_manifest(mdir, [seg])


# =====================================================================
# E. 安全存储、行程复核 API 与前端竞态（QA-003, 004, 009, 029, 032, 043; High #1-#4, Low #60）
# =====================================================================


def test_template_store_encv2_aad_v1_compat_plaintext_reject_and_delete(tmp_path: Path) -> None:
    """High #1-#2, Med #34-#38：ENCv2 AAD 防跨行拷贝/回滚、兼容 ENCv1、拒明文、注销清理工单并审计。"""
    db = tmp_path / "sec.sqlite3"
    key = "super-strong-template-encryption-key-32!"
    store = VoiceTemplateStore(db, encryption_key=key)

    v1 = np.zeros(192, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(192, dtype=np.float32)
    v2[1] = 1.0
    store.enroll_driver("DRV-A", [v1], encoder_id="enc")
    store.enroll_driver("DRV-B", [v2], encoder_id="enc")
    store.create_review_ticket(
        driver_id="DRV-A", cosine_similarity=0.5, natural_speech_prob=0.9, ai_note="note"
    )

    # 1. 验证 WAL 和 ENCv2 前缀，并验证把 DRV-A 密文跨行拷贝到 DRV-B 被 AAD 拦截
    with sqlite3.connect(db) as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        cipher_a = conn.execute(
            "SELECT embedding_json FROM driver_templates WHERE driver_id = 'DRV-A'"
        ).fetchone()[0]
        assert str(cipher_a).startswith("ENCv3:")
        conn.execute(
            "UPDATE driver_templates SET embedding_json = ? WHERE driver_id = 'DRV-B'",
            (cipher_a,),
        )
    with pytest.raises(AudioValidationError, match="完整性校验失败"):
        store.get_template("DRV-B", encoder_id="enc")

    # 2. 防版本回滚：把 DRV-A 升级到 v2，再把 v1 密文写回 version=2 行 -> AAD 拦截
    store.enroll_driver("DRV-A", [v2], encoder_id="enc")
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE driver_templates SET embedding_json = ? WHERE driver_id = 'DRV-A'",
            (cipher_a,),
        )
    with pytest.raises(AudioValidationError, match="完整性校验失败"):
        store.get_template("DRV-A", encoder_id="enc")

    # 3. 兼容读取旧 ENCv1 密文
    raw_plain = json.dumps([round(float(x), 6) for x in v1.tolist()])
    nonce = secrets.token_bytes(16)
    enc_k = hashlib.pbkdf2_hmac("sha256", key.encode("utf-8"), b"voice-enc:" + nonce, 10_000, 32)
    mac_k = hashlib.pbkdf2_hmac("sha256", key.encode("utf-8"), b"voice-mac:" + nonce, 10_000, 32)
    out = bytearray()
    ctr = 0
    raw_b = raw_plain.encode("utf-8")
    while len(out) < len(raw_b):
        out.extend(hmac.new(enc_k, nonce + ctr.to_bytes(4, "big"), hashlib.sha256).digest())
        ctr += 1
    cipher_bytes = bytes(a ^ b for a, b in zip(raw_b, bytes(out[: len(raw_b)]), strict=True))
    tag = hmac.new(mac_k, nonce + cipher_bytes, hashlib.sha256).hexdigest()
    enc_v1 = f"ENCv1:{nonce.hex()}:{base64.urlsafe_b64encode(cipher_bytes).decode('ascii')}:{tag}"
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE driver_templates SET embedding_json = ? WHERE driver_id = 'DRV-A'",
            (enc_v1,),
        )
    loaded_v1, loaded_ver = store.get_template("DRV-A", encoder_id="enc")  # type: ignore[misc]
    assert loaded_ver == 2 and np.allclose(loaded_v1, v1, atol=1e-4)

    # 4. 配置加密密钥时拒绝静默读取明文行
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE driver_templates SET embedding_json = ? WHERE driver_id = 'DRV-B'",
            (raw_plain,),
        )
    with pytest.raises(AudioValidationError, match="拒绝读取未加密的明文模板"):
        store.get_template("DRV-B", encoder_id="enc")

    # 5. 注销司机：删除模板 + 关联 review_tickets + 写入 deletion_audit（保留 trip_reviews）
    reviews = TripReviews(db)
    reviews.open(
        trip_id="TR-KEEP-1",
        driver_id="DRV-A",
        trigger="passenger_report",
        risk_ref="RK-1",
        audio_ref=None,
        result=None,
        encoder="enc",
        thresholds=(0.38, 0.62),
    )
    assert store.delete_driver("DRV-A") is True
    assert store.get_template("DRV-A", encoder_id="enc") is None
    assert store.list_review_tickets() == []
    assert reviews.get("TR-KEEP-1")["trip_id"] == "TR-KEEP-1"
    with sqlite3.connect(db) as conn:
        audit = conn.execute(
            "SELECT deleted_templates, deleted_tickets FROM deletion_audit WHERE driver_id = 'DRV-A'"
        ).fetchone()
    assert audit == (1, 1)


def test_trip_review_summarize_keys_global_ref_uniqueness_and_api_hardening(tmp_path: Path) -> None:
    """QA-029, QA-032, QA-043, High #3, Med #39-#40, Low #60：键一致、全局防复用、快速 409、分页头、非 ASCII Token。"""
    # 1. QA-043：summarize(None) 与正常行程键集合一致
    none_summary = summarize(None)
    normal_summary = summarize(
        SimpleNamespace(segments=[], template_version=1, excluded_overlap_count=0)
    )
    assert set(none_summary.keys()) == set(normal_summary.keys())
    assert none_summary["excluded_overlap_count"] == 0

    # 2. 全局 evidence_ref / referral_ref 防跨行程复用
    db = tmp_path / "api_hardening.sqlite3"
    reviews = TripReviews(db)
    for tid, rref in (("TR-1", "RISK-1"), ("TR-2", "RISK-2")):
        reviews.open(
            trip_id=tid,
            driver_id="DRV-1",
            trigger="passenger_report",
            risk_ref=rref,
            audio_ref=None,
            result=None,
            encoder="enc",
            thresholds=(0.38, 0.62),
        )
    reviews.act(
        "TR-1",
        ReviewAction(
            version=1,
            action="refer",
            evidence_type="offline_review",
            evidence_ref="GLOBAL-EV-1",
            referral_ref="GLOBAL-REF-1",
        ),
        "auditor",
    )
    with pytest.raises(ReviewConflict, match="禁止跨行程复用"):
        reviews.act(
            "TR-2",
            ReviewAction(
                version=1,
                action="verify",
                evidence_type="identity_recheck",
                evidence_ref="GLOBAL-EV-1",
            ),
            "auditor",
        )

    # 3. API 加固验证：driver_id 格式、>16 文件限制、非 ASCII token 401/403、重复建单快速 409、分页头
    verify_calls = 0

    def _counting_verify(**_kw):
        nonlocal verify_calls
        verify_calls += 1
        return SimpleNamespace(
            segments=[],
            template_version=1,
            excluded_overlap_count=0,
        )

    cfg = Settings(
        _env_file=None,
        api_auth_token="A9x!q2Wz9#Lm4$vN8@pR3&sT6*uY1^c",
        reviewer_api_token="rev-secret-token-1234567890",
        reviewer_id="rev-team",
        store_db_path=db,
    )
    store = VoiceTemplateStore(db)
    pipe = SimpleNamespace(
        settings=cfg,
        store=store,
        filter_weights_loaded=True,
        vad=SimpleNamespace(mode="stub"),
        campp=SimpleNamespace(mode="stub", encoder_id="stub:1"),
        review_llm=SimpleNamespace(mode="mock"),
        reject_threshold=0.38,
        accept_threshold=0.62,
        verify_recording_bytes=_counting_verify,
        enroll_driver_from_bytes=lambda *_a, **_k: None,
    )
    app = create_app(settings=cfg, pipeline=pipe)
    with TestClient(app) as client:
        api_hdr = {"Authorization": "Bearer " + cfg.api_auth_token.get_secret_value()}
        rev_hdr = {"Authorization": "Bearer " + cfg.reviewer_api_token.get_secret_value()}

        # Low #60：原始 HTTP 字节流中的非 ASCII Bearer Token 必须返回 401/403 而非 500
        req_api = client.build_request("DELETE", "/api/v1/drivers/DRV-1")
        req_api.headers.raw.append((b"authorization", b"Bearer caf\xe9-token-\xff"))
        r_non_ascii_api = client.send(req_api)
        assert r_non_ascii_api.status_code == 401

        req_rev = client.build_request("GET", "/api/v1/trip-reviews")
        req_rev.headers.raw.append((b"authorization", b"Bearer caf\xe9-token-\xff"))
        r_non_ascii_rev = client.send(req_rev)
        assert r_non_ascii_rev.status_code == 403

        # driver_id 非法字符（斜杠、空格、换行）被 422 拒绝
        for bad_driver in ("DRV/bad", "DRV bad", "DRV\nbad"):
            r_bad = client.post(
                "/api/v1/trip-reviews",
                headers=api_hdr,
                data={
                    "trip_id": "TR-BAD-DRV",
                    "driver_id": bad_driver,
                    "trigger": "identity_alert",
                    "risk_ref": "RK-BAD",
                },
            )
            assert r_bad.status_code == 422

        # High #3：单次注册上传超过 16 个文件被 422 拒绝
        too_many = [("files", (f"f{i}.wav", b"RIFF", "audio/wav")) for i in range(17)]
        r_many = client.post(
            "/api/v1/drivers/enroll",
            headers=api_hdr,
            data={"driver_id": "DRV-1"},
            files=too_many,
        )
        assert r_many.status_code == 422

        # QA-029：对已存在的 TR-2 重复建单，带音频上传也不触发 verify_recording_bytes，直接快速 409
        r_dup = client.post(
            "/api/v1/trip-reviews",
            headers=api_hdr,
            data={
                "trip_id": "TR-2",
                "driver_id": "DRV-1",
                "trigger": "passenger_report",
                "risk_ref": "RK-DUP",
                "audio_ref": "AUD-DUP",
            },
            files={"file": ("trip.wav", b"dummy", "audio/wav")},
        )
        assert r_dup.status_code == 409
        assert verify_calls == 0

        # QA-032：分页与响应头 X-Total-Count / X-Has-More（新增 2 条后总 pending=3）
        for tid in ("TR-3", "TR-4"):
            r_open = client.post(
                "/api/v1/trip-reviews",
                headers=api_hdr,
                data={
                    "trip_id": tid,
                    "driver_id": "DRV-1",
                    "trigger": "identity_alert",
                    "risk_ref": f"RK-{tid}",
                },
            )
            assert r_open.status_code == 201

        page1 = client.get("/api/v1/trip-reviews?limit=2&offset=0", headers=rev_hdr)
        assert page1.status_code == 200
        assert len(page1.json()) == 2
        assert page1.headers["X-Total-Count"] == "3"
        assert page1.headers["X-Has-More"] == "true"

        page2 = client.get("/api/v1/trip-reviews?limit=2&offset=2", headers=rev_hdr)
        assert page2.status_code == 200
        assert len(page2.json()) == 1
        assert page2.headers["X-Total-Count"] == "3"
        assert page2.headers["X-Has-More"] == "false"


def test_web_console_js_race_conditions_and_pagination_via_node() -> None:
    """QA-003, QA-004, QA-009, QA-032：通过真实 Node 运行 index.html 脚本验证前端竞态与分页。"""
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("无 node 可执行文件，跳过前端脚本验证（第99条）")
    html = (PROJECT_ROOT / "src" / "driver_voice_verify" / "api" / "static" / "index.html").read_text(
        encoding="utf-8"
    )
    match = re.search(r"<script>([\s\S]*?)</script>", html)
    assert match is not None
    script_src = match.group(1)

    harness = r"""
const vm = require("vm");
const assert = require("assert");

function makeElement(id) {
  return { id, textContent: "", innerHTML: "", value: "", disabled: false };
}

const elements = {};
for (const id of [
  "readyMeta", "reviewerToken", "queueStatus", "queueList",
  "btnPrevPage", "btnNextPage", "pagerInfo", "actionNotice",
  "caseDetail", "evidenceRef", "referralRef",
  "btnRecheck", "btnVerify", "btnRefer"
]) {
  elements[id] = makeElement(id);
}

const pendingResolvers = {};
let fetchQueueHandler = null;

function makeResponse(ok, status, data, hdrs = {}) {
  return {
    ok,
    status,
    headers: { get: (k) => (k in hdrs ? hdrs[k] : null) },
    json: async () => data,
  };
}

const sandbox = {
  console,
  setTimeout,
  clearTimeout,
  encodeURIComponent,
  AbortController,
  document: { getElementById: (id) => elements[id] || null },
  fetch: (url, opts = {}) => {
    if (url === "/readyz") {
      return Promise.resolve(makeResponse(true, 200, { thresholds: { reject: 0.4, accept: 0.65 } }));
    }
    if (url.startsWith("/api/v1/trip-reviews?")) {
      return fetchQueueHandler(url, opts);
    }
    return new Promise((resolve, reject) => {
      if (opts.signal) {
        opts.signal.addEventListener("abort", () => {
          const e = new Error("Aborted");
          e.name = "AbortError";
          reject(e);
        });
      }
      pendingResolvers[url + "::" + (opts.method || "GET")] = resolve;
    });
  },
};

vm.createContext(sandbox);
vm.runInContext(script_src_placeholder, sandbox);

(async () => {
  // 1. 测试分页：X-Total-Count / X-Has-More
  fetchQueueHandler = async (url) => {
    if (url.includes("offset=0")) {
      return makeResponse(true, 200, [{ trip_id: "T1", driver_id: "D1", state: "pending", trigger: "identity_alert", signal: "no_audio", version: 1 }], {
        "X-Total-Count": "75", "X-Has-More": "true"
      });
    }
    return makeResponse(true, 200, [{ trip_id: "T51", driver_id: "D2", state: "pending", trigger: "identity_alert", signal: "no_audio", version: 1 }], {
      "X-Total-Count": "75", "X-Has-More": "false"
    });
  };
  await sandbox.loadQueue(0);
  assert.strictEqual(elements.btnPrevPage.disabled, true);
  assert.strictEqual(elements.btnNextPage.disabled, false);
  assert.ok(elements.queueStatus.textContent.includes("75"));
  await sandbox.nextPage();
  assert.strictEqual(elements.btnPrevPage.disabled, false);
  assert.strictEqual(elements.btnNextPage.disabled, true);

  // 2. QA-003：快速连切 T1(慢) -> T2(快)，T1 晚到不能覆盖 T2
  const pT1 = sandbox.loadCase("T1");
  assert.strictEqual(elements.btnVerify.disabled, true);
  const pT2 = sandbox.loadCase("T2");
  pendingResolvers["/api/v1/trip-reviews/T2::GET"](makeResponse(true, 200, {
    trip_id: "T2", driver_id: "D2", state: "pending", version: 1, trigger: "identity_alert", risk_ref: "R2", signal: "no_audio"
  }));
  await pT2;
  // 即使 T1 解析器被晚触发，也应被 abort/seq 拦住
  pendingResolvers["/api/v1/trip-reviews/T1::GET"](makeResponse(true, 200, {
    trip_id: "T1", driver_id: "D1", state: "pending", version: 1, trigger: "identity_alert", risk_ref: "R1", signal: "no_audio"
  }));
  await pT1;
  assert.ok(elements.caseDetail.textContent.includes("行程号: T2"));
  assert.strictEqual(elements.btnVerify.disabled, false);

  // 3. QA-009：切到失败行程 T_ERR -> 清空 currentCase 且禁用按钮
  const pErr = sandbox.loadCase("T_ERR");
  pendingResolvers["/api/v1/trip-reviews/T_ERR::GET"](makeResponse(false, 404, { message: "不存在" }));
  await pErr;
  assert.strictEqual(elements.btnVerify.disabled, true);
  assert.strictEqual(elements.btnRecheck.disabled, true);
  assert.strictEqual(elements.btnRefer.disabled, true);
  // 此时误点提交不会发出网络请求
  await sandbox.submitAction("verify", "identity_recheck");
  assert.ok(elements.caseDetail.textContent.includes("请先从左侧选择"));

  // 4. QA-004：在 T2 发出 submitAction 后，响应未回前切到 T3，T2 响应不得覆盖 T3
  const pReloadT2 = sandbox.loadCase("T2");
  pendingResolvers["/api/v1/trip-reviews/T2::GET"](makeResponse(true, 200, {
    trip_id: "T2", driver_id: "D2", state: "pending", version: 1, trigger: "identity_alert", risk_ref: "R2", signal: "no_audio"
  }));
  await pReloadT2;
  elements.evidenceRef.value = "EV-T2";
  const pSub = sandbox.submitAction("verify", "identity_recheck");
  // 提交进行中切到 T3
  const pT3 = sandbox.loadCase("T3");
  pendingResolvers["/api/v1/trip-reviews/T3::GET"](makeResponse(true, 200, {
    trip_id: "T3", driver_id: "D3", state: "pending", version: 1, trigger: "identity_alert", risk_ref: "R3", signal: "no_audio"
  }));
  await pT3;
  // T2 的 POST 响应迟到返回
  pendingResolvers["/api/v1/trip-reviews/T2/actions::POST"](makeResponse(true, 200, {
    trip_id: "T2", driver_id: "D2", state: "verified", version: 2, trigger: "identity_alert", risk_ref: "R2", signal: "no_audio"
  }));
  await pSub;
  assert.ok(elements.caseDetail.textContent.includes("行程号: T3"), "旧单提交响应误覆盖了新单 T3");
  assert.ok(elements.actionNotice.textContent.includes("T2"));

  console.log("NODE_WEB_CONSOLE_CHECKS_OK");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
""".replace("script_src_placeholder", json.dumps(script_src))

    proc = subprocess.run(
        [node_bin, "-e", harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Node 前端验证失败:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    assert "NODE_WEB_CONSOLE_CHECKS_OK" in proc.stdout
