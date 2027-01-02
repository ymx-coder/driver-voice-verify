"""验证音频热点优化（Conv+BN 融合、channels_last 批推理、缓存特征）与参考路径的数值等价性。"""

from __future__ import annotations

import numpy as np
import torch

from driver_voice_verify.adapters.camplusplus import CAMPlusPlusAdapter
from driver_voice_verify.adapters.review_llm import MockReviewLLMClient
from driver_voice_verify.adapters.vad import OfflineAcousticVAD
from driver_voice_verify.audio import (
    build_speaker_profile,
    extract_log_mel,
    synthesize_segment_waveform,
)
from driver_voice_verify.config import Settings
from driver_voice_verify.models import TinyAudioCNN
from driver_voice_verify.models.tiny_audio_cnn import build_eval_inference_copy
from driver_voice_verify.verification import DriverVoiceVerificationPipeline, VoiceTemplateStore


class _ConstCAMPP(CAMPlusPlusAdapter):
    def __init__(self) -> None:
        self.mode = "test_stub"
        self.embedding_dim = 192
        self._vec = np.zeros(192, dtype=np.float32)
        self._vec[0] = 1.0

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        return self._vec.copy()


def test_fused_channels_last_cnn_matches_unfused_reference() -> None:
    torch.manual_seed(42)
    model = TinyAudioCNN().eval()
    fused = build_eval_inference_copy(model)
    rng = np.random.default_rng(123)
    batch = torch.from_numpy(rng.standard_normal((5, 1, 64, 149)).astype(np.float32))
    with torch.no_grad():
        ref = model.predict_natural_speech_prob(batch).numpy()
        got = fused.predict_natural_speech_prob(batch.to(memory_format=torch.channels_last)).numpy()
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)
    # 原模型保持未融合状态，参数统计不变
    assert any(isinstance(m, torch.nn.BatchNorm2d) for m in model.modules())


def test_batched_multi_window_filter_matches_single_window(tmp_path) -> None:
    torch.manual_seed(7)
    model = TinyAudioCNN().eval()
    cfg = Settings(
        app_env="development",
        store_db_path=tmp_path / "hp.sqlite3",
        filter_threshold=0.5,
    )
    pipe = DriverVoiceVerificationPipeline(
        settings=cfg,
        filter_model=model,
        vad_adapter=OfflineAcousticVAD(),
        campp_adapter=_ConstCAMPP(),
        review_llm=MockReviewLLMClient(),
        store=VoiceTemplateStore(tmp_path / "hp.sqlite3"),
        use_calibrated_thresholds=False,
    )
    drv = build_speaker_profile("DRV-HP-01", "driver", seed=11)
    mels = [
        extract_log_mel(synthesize_segment_waveform(drv, segment_seed=20 + i, duration_sec=2.0))
        for i in range(4)
    ]
    seq_probs = [pipe.predict_natural_speech_prob(mel) for mel in mels]
    bat_probs = pipe._predict_natural_speech_probs_batch(mels)
    np.testing.assert_allclose(bat_probs, seq_probs, atol=1e-5, rtol=1e-5)
