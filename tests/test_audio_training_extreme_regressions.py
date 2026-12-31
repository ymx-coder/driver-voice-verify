"""Ordinary frontend cache and interrupted artifact publication regressions."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from driver_voice_verify.audio.features import build_mel_filterbank

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_models  # noqa: E402


def test_filterbank_parameter_type_checked_even_with_warm_cache() -> None:
    build_mel_filterbank.cache_clear()
    try:
        with pytest.raises(ValueError, match="n_fft"):
            build_mel_filterbank(n_fft=512.0)
        assert build_mel_filterbank(n_fft=512).shape == (64, 257)
        with pytest.raises(ValueError, match="n_fft"):
            build_mel_filterbank(n_fft=512.0)
    finally:
        build_mel_filterbank.cache_clear()


def test_training_publish_rolls_back_on_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target"
    staging = tmp_path / "staging"
    target.mkdir()
    staging.mkdir()
    pairs = []
    for name in ("model_a.pt", "model_b.pt"):
        src, dst = staging / name, target / name
        src.write_text(f"new-{name}", encoding="utf-8")
        dst.write_text(f"old-{name}", encoding="utf-8")
        pairs.append((src, dst))

    real_replace = os.replace

    def interrupted(src, dst):
        if Path(src) == pairs[1][0]:
            raise KeyboardInterrupt("simulated user cancellation")
        return real_replace(src, dst)

    monkeypatch.setattr(train_models.os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt, match="simulated user cancellation"):
        train_models._publish_staged_files(pairs, staging / "backup")
    for _, dst in pairs:
        assert dst.read_text(encoding="utf-8") == f"old-{dst.name}"


def test_model_prediction_preserves_mixed_submodule_training_states() -> None:
    import torch

    from driver_voice_verify.models import TinyAudioCNN

    model = TinyAudioCNN()
    model.train()
    # Common fine-tuning setup: the overall model trains while a frozen
    # normalization layer retains its running statistics.
    model.stem[1].eval()
    before = [module.training for module in model.modules()]
    result = model.predict_natural_speech_prob(torch.zeros(2, 1, 64, 149))
    assert result.shape == (2,)
    assert torch.isfinite(result).all()
    assert [module.training for module in model.modules()] == before
