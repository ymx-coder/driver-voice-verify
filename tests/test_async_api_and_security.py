"""异步 API 回归、并发限流、Bearer 鉴权、声纹静态加密与注销删除测试。"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import httpx
import numpy as np
import pytest

from driver_voice_verify.adapters.camplusplus import CAMPlusPlusAdapter
from driver_voice_verify.adapters.review_llm import MockReviewLLMClient
from driver_voice_verify.adapters.vad import OfflineAcousticVAD
from driver_voice_verify.api import create_app
from driver_voice_verify.audio import (
    build_speaker_profile,
    synthesize_segment_waveform,
    write_wav_pcm16,
)
from driver_voice_verify.config import Settings
from driver_voice_verify.models import TinyAudioCNN
from driver_voice_verify.verification import DriverVoiceVerificationPipeline, VoiceTemplateStore


class _StubCAMPP(CAMPlusPlusAdapter):
    def __init__(self, vec: np.ndarray) -> None:
        self.mode = "test_stub"
        self.embedding_dim = 192
        self._vec = vec / np.linalg.norm(vec)

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        return self._vec.astype(np.float32)


class _PassFilter(TinyAudioCNN):
    def predict_natural_speech_prob(self, log_mel_tensor):  # type: ignore[override]
        import torch

        return torch.full((log_mel_tensor.shape[0],), 0.96)


@pytest.mark.asyncio
async def test_async_api_auth_encryption_and_delete(tmp_path: Path) -> None:
    vec = np.zeros(192, dtype=np.float32)
    vec[0] = 1.0
    token = "voice-verify-prod-api-token-32chars!!"
    enc_key = "voice-template-aes-hmac-key-32chars!!"
    db_path = tmp_path / "encrypted.sqlite3"
    cfg = Settings(
        app_env="production",
        api_auth_token=token,
        template_encryption_key=enc_key,
        store_db_path=db_path,
        inference_concurrency=2,
    )
    store = VoiceTemplateStore(db_path, encryption_key=enc_key)
    pipe = DriverVoiceVerificationPipeline(
        settings=cfg,
        filter_model=_PassFilter(),
        vad_adapter=OfflineAcousticVAD(),
        campp_adapter=_StubCAMPP(vec),
        review_llm=MockReviewLLMClient(),
        store=store,
        use_calibrated_thresholds=False,
    )
    app = create_app(settings=cfg, pipeline=pipe)

    drv = build_speaker_profile("DRV-SEC-01", "driver", seed=77)
    wav = synthesize_segment_waveform(drv, segment_seed=78, duration_sec=2.0)
    wav_path = tmp_path / "drv_sec.wav"
    write_wav_pcm16(wav_path, wav, sample_rate=16000)
    raw = wav_path.read_bytes()

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            ready = await client.get("/readyz")
            assert ready.status_code == 200
            assert ready.json()["auth_enabled"] is True
            assert ready.json()["template_encryption_enabled"] is True

            # 未带 Bearer Token 必须被拒绝
            denied = await client.post(
                "/api/v1/drivers/enroll",
                data={"driver_id": "DRV-SEC-01"},
                files=[("files", ("drv.wav", raw, "audio/wav"))],
            )
            assert denied.status_code == 401

            headers = {"Authorization": f"Bearer {token}"}
            enr = await client.post(
                "/api/v1/drivers/enroll",
                data={"driver_id": "DRV-SEC-01"},
                files=[("files", ("drv.wav", raw, "audio/wav"))],
                headers=headers,
            )
            assert enr.status_code == 200

            # 核查数据库内声纹向量已使用 ENCv2 认证加密（含 AAD 绑定），非明文 JSON 数组
            conn = sqlite3.connect(db_path)
            stored_val = conn.execute(
                "SELECT embedding_json FROM driver_templates WHERE driver_id = 'DRV-SEC-01'"
            ).fetchone()[0]
            conn.close()
            assert str(stored_val).startswith("ENCv3:")

            # 并发两次异步核验请求
            r1, r2 = await asyncio.gather(
                client.post(
                    "/api/v1/verify/recording",
                    data={"driver_id": "DRV-SEC-01"},
                    files={"file": ("trip1.wav", raw, "audio/wav")},
                    headers=headers,
                ),
                client.post(
                    "/api/v1/verify/recording",
                    data={"driver_id": "DRV-SEC-01"},
                    files={"file": ("trip2.wav", raw, "audio/wav")},
                    headers=headers,
                ),
            )
            assert r1.status_code == 200 and r2.status_code == 200
            assert r1.json()["overall_decision"] == "ACCEPT_MATCH"

            # 显式注销并物理删除敏感声纹模板
            deleted = await client.delete("/api/v1/drivers/DRV-SEC-01", headers=headers)
            assert deleted.status_code == 200 and deleted.json()["deleted"] is True
            deleted_again = await client.delete("/api/v1/drivers/DRV-SEC-01", headers=headers)
            assert deleted_again.status_code == 404
