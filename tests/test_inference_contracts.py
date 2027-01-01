"""音频输入、切分、双模型隔离和预训练模型的接口约定。"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from driver_voice_verify.adapters import SileroOnnxVAD, create_campp_adapter, create_vad_adapter
from driver_voice_verify.audio import build_speaker_profile, synthesize_segment_waveform
from driver_voice_verify.audio.intervals import verification_windows
from driver_voice_verify.config import Settings
from driver_voice_verify.exceptions import ModelLoadError
from driver_voice_verify.schemas import SpeechInterval


def test_verification_windows_are_non_overlapping_and_exclude_shared_speech() -> None:
    intervals = [SpeechInterval(start_sec=0, end_sec=6), SpeechInterval(start_sec=5.5, end_sec=10)]
    exclusions = [SpeechInterval(start_sec=7, end_sec=8), SpeechInterval(start_sec=1.5, end_sec=2)]
    windows = list(
        verification_windows(
            intervals, exclusions, samples=160000, sample_rate=16000, min_seconds=0.4, max_seconds=3
        )
    )
    assert windows == [
        (0, 24000),
        (32000, 64000),
        (64000, 96000),
        (96000, 112000),
        (128000, 160000),
    ]
    assert all(6400 <= end - start <= 48000 for start, end in windows)


def test_strict_modes_never_substitute_a_different_encoder(tmp_path: Path) -> None:
    missing = str(tmp_path / "missing.onnx")
    cfg = Settings(
        vad_mode="onnx", campp_mode="onnx", campp_onnx_path=missing, silero_vad_onnx_path=missing
    )
    with pytest.raises(ModelLoadError, match="CAM"):
        create_campp_adapter(cfg)
    with pytest.raises(ModelLoadError, match="Silero"):
        create_vad_adapter(cfg)


def test_filter_threshold_explicit_setting_overrides_validation_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FILTER_THRESHOLD", raising=False)
    path = tmp_path / "tiny_audio_cnn.pt"
    report = tmp_path / "train_summary.json"
    report.write_text(json.dumps({"campp_local_encoder": {}}), encoding="utf-8")
    assert Settings(_env_file=None, filter_checkpoint_path=path).filter_threshold == 0.5
    report.write_text(
        json.dumps({"tiny_audio_cnn": {"val_tuned_filter_threshold": 0.42}}), encoding="utf-8"
    )
    assert Settings(_env_file=None, filter_checkpoint_path=path).filter_threshold == 0.42
    assert (
        Settings(
            _env_file=None, filter_checkpoint_path=path, filter_threshold=0.65
        ).filter_threshold
        == 0.65
    )


def test_silero_context_is_local_to_each_recording(tmp_path: Path) -> None:
    """尾帧不足 512 点仍需送入模型，下一条录音重新从零状态开始。"""
    seen: list[tuple[np.ndarray, np.ndarray]] = []

    class Session:
        def run(self, _names, feeds):
            seen.append((feeds["input"].copy(), feeds["state"].copy()))
            return np.array([[0.99]], dtype=np.float32), feeds["state"] + 1

    adapter = SileroOnnxVAD(tmp_path / "missing.onnx")
    adapter._session = Session()
    pcm = np.ones(8000, dtype=np.float32)
    for _ in range(2):
        result = adapter.detect_speech(pcm)
        assert len(result) == 1 and result[0].end_sec == 0.5
    assert len(seen) == 32
    for index in (0, 16):
        frame, state = seen[index]
        assert frame.shape == (1, 576)
        assert not frame[0, :64].any() and not state.any()
        assert seen[index + 1][0].all()
        assert not seen[index + 15][0][0, -192:].any()


# Capture opt-in model paths at collection: the environment-isolation fixture
# intentionally removes application settings before each test executes.
_TEST_CAMPP_ONNX_PATH = os.getenv("CAMPP_ONNX_PATH", "")
_TEST_SILERO_VAD_ONNX_PATH = os.getenv("SILERO_VAD_ONNX_PATH", "")


@pytest.mark.skipif(
    not (_TEST_CAMPP_ONNX_PATH and _TEST_SILERO_VAD_ONNX_PATH),
    reason="提供 CAMPP_ONNX_PATH 和 SILERO_VAD_ONNX_PATH 后可运行预训练模型集成测试。",
)
def test_installed_pretrained_onnx_models() -> None:
    """权重由环境变量提供。该测试检查推理链路，不使用合成音频推断真实错误率。"""
    cfg = Settings(
        vad_mode="onnx",
        campp_mode="onnx",
        campp_onnx_path=_TEST_CAMPP_ONNX_PATH,
        silero_vad_onnx_path=_TEST_SILERO_VAD_ONNX_PATH,
    )
    vad = create_vad_adapter(cfg)
    encoder = create_campp_adapter(cfg)
    assert vad.mode == "silero_onnx" and encoder.mode == "campp_onnx"
    assert not vad.detect_speech(np.zeros(48000, dtype=np.float32))
    speaker = build_speaker_profile("probe", "driver", seed=9)
    pcm = synthesize_segment_waveform(speaker, segment_seed=45, duration_sec=3)
    embedding = encoder.extract_waveform(pcm)
    assert embedding.shape == (192,)
    assert np.linalg.norm(embedding) == pytest.approx(1, abs=1e-5)
    with pytest.raises(ValueError, match="80"):
        encoder.extract_embedding(np.ones((64, 149), dtype=np.float32))
