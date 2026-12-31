"""验证显式注入本地替代实现时的行为。严格 ONNX 配置单独测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from driver_voice_verify.adapters import (
    EndpointCAMPlusPlusAdapter,
    LocalCAMPlusPlusMockAdapter,
    OnnxCAMPlusPlusAdapter,
    OpenAICompatibleReviewLLMClient,
    SileroOnnxVAD,
)


def test_vad_campp_and_review_llm_graceful_fallback(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.onnx"

    vad = SileroOnnxVAD(missing)
    assert vad.mode == "offline_mock_fallback"
    t = np.linspace(0.0, 2.0, 32000, dtype=np.float32)
    wav = 0.4 * np.sin(2.0 * np.pi * 220.0 * t)
    intervals = vad.detect_speech(wav, sample_rate=16000)
    assert len(intervals) >= 1

    local_cam = LocalCAMPlusPlusMockAdapter(checkpoint_path=None)
    onnx_cam = OnnxCAMPlusPlusAdapter(missing, fallback=local_cam)
    assert onnx_cam.mode == "local_mock"  # 显式备用初始化以本地坐标系正式运行，可注册
    assert onnx_cam.initialized_via_fallback is True
    mel = np.random.default_rng(0).normal(0.0, 1.0, size=(64, 149)).astype(np.float32)
    vec1 = onnx_cam.extract_embedding(mel)
    assert vec1.shape == (192,)
    assert abs(float(np.linalg.norm(vec1)) - 1.0) < 1e-4

    ep_cam = EndpointCAMPlusPlusAdapter(
        endpoint_url="http://127.0.0.1:19998/embed",
        api_key="sk-test-unreachable",
        fallback=local_cam,
        timeout_seconds=0.5,
    )
    vec2 = ep_cam.extract_embedding(mel)
    assert vec2.shape == (192,)
    assert ep_cam.mode == "local_mock_fallback"

    review_llm = OpenAICompatibleReviewLLMClient(
        base_url="http://127.0.0.1:19998/v1",
        api_key="sk-test-unreachable",
        model="Qwen2.5-7B-Instruct",
        timeout_seconds=0.5,
    )
    note = review_llm.generate_review_note(
        driver_id="DRV-001",
        cosine_similarity=0.51,
        natural_speech_prob=0.92,
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    assert "严禁自动更新声纹模板" in note
    assert review_llm.mode == "mock_fallback"
