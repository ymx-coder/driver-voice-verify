"""Stage 5 测试：严格校验 TinyAudioCNN 含 8 个残差块、约 67 万参数、FP32 权重约 2.7 MB。"""

from __future__ import annotations

from pathlib import Path

import torch

from driver_voice_verify.models import (
    LightCAMPlusPlusEncoder,
    TinyAudioCNN,
    count_parameters,
    count_residual_blocks,
    save_fp32_checkpoint,
)


def test_tiny_audio_cnn_architecture_params_and_fp32_size(tmp_path: Path) -> None:
    model = TinyAudioCNN()
    assert count_residual_blocks(model) == 8

    params = count_parameters(model)
    assert 650_000 <= params <= 690_000, f"参数量 {params} 偏离约 67 万参考值"

    ckpt = tmp_path / "tiny_audio_cnn.pt"
    size_mb = save_fp32_checkpoint(model, ckpt)
    assert 2.55 <= size_mb <= 2.85, f"FP32 权重体积 {size_mb:.3f} MB 偏离约 2.7 MB 参考值"

    dummy = torch.randn(2, 1, 64, 149)
    probs = model.predict_natural_speech_prob(dummy)
    assert probs.shape == (2,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))


def test_light_campp_outputs_l2_normalized_192d_embeddings() -> None:
    encoder = LightCAMPlusPlusEncoder(n_mels=64, embedding_dim=192)
    encoder.eval()
    dummy = torch.randn(3, 1, 64, 149)
    with torch.no_grad():
        emb = encoder(dummy)
    assert emb.shape == (3, 192)
    norms = torch.linalg.norm(emb, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)
