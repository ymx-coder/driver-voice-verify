"""模型安装只检查本地临时文件，不依赖外网。"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

from driver_voice_verify.config import Settings

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import prepare_models  # noqa: E402


def test_detect_truncated_model_before_loading(tmp_path: Path, monkeypatch) -> None:
    digest = hashlib.sha256(b"model").hexdigest()
    monkeypatch.setattr(prepare_models, "MODELS", {"sample.onnx": ("unused", digest)})
    model = tmp_path / "sample.onnx"
    model.write_bytes(b"mo")
    with pytest.raises(ValueError, match="指定版本"):
        prepare_models.prepare(tmp_path, check_only=True)
    assert model.read_bytes() == b"mo"
    model.write_bytes(b"model")
    prepare_models.prepare(tmp_path, check_only=True)


def test_profile_is_repeatable_and_preserves_user_changes(tmp_path: Path, monkeypatch) -> None:
    for name in ("SILERO_VAD_ONNX_PATH", "CAMPP_ONNX_PATH", "STORE_DB_PATH", "REPORTS_DIR"):
        monkeypatch.delenv(name, raising=False)
    models = tmp_path / "model files"
    runtime = tmp_path / "runtime"
    profile = tmp_path / ".env"
    for _ in range(2):
        prepare_models.write_profile(models, profile, runtime)
    settings = Settings(_env_file=profile)
    assert Path(settings.campp_onnx_path) == models / "campp.onnx"
    assert Path(settings.silero_vad_onnx_path) == models / "silero_vad.onnx"
    assert settings.store_db_path == runtime / "voice_pretrained.sqlite3"
    assert settings.reports_dir == runtime / "reports"
    profile.write_text("FILTER_THRESHOLD=0.6", encoding="utf-8")
    with pytest.raises(FileExistsError):
        prepare_models.write_profile(models, profile, runtime)
    assert profile.read_text(encoding="utf-8") == "FILTER_THRESHOLD=0.6"
