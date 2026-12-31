"""Stage 5 测试：双阈值决策（0.38/0.62）、待复核严禁自动写模板、EER 计算与 FastAPI 端到端接口。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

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
from driver_voice_verify.verification import (
    DriverVoiceVerificationPipeline,
    VoiceTemplateStore,
    compute_eer,
    evaluate_dual_thresholds,
)


class _DeterministicTestCAMPP(CAMPlusPlusAdapter):
    """测试专用可精确控制余弦相似度的 192 维桩适配器。"""

    def __init__(self, fixed_vec: np.ndarray) -> None:
        self.mode = "test_stub"
        self.embedding_dim = 192
        self._vec = fixed_vec / np.linalg.norm(fixed_vec)

    def set_vector(self, vec: np.ndarray) -> None:
        self._vec = vec / np.linalg.norm(vec)

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        return self._vec.astype(np.float32)


class _AlwaysPassFilter(TinyAudioCNN):
    def predict_natural_speech_prob(self, log_mel_tensor):  # type: ignore[override]
        import torch

        return torch.full((log_mel_tensor.shape[0],), 0.95)


def test_dual_threshold_and_manual_review_never_auto_updates_template(tmp_path: Path) -> None:
    base_vec = np.zeros(192, dtype=np.float32)
    base_vec[0] = 1.0
    ortho_vec = np.zeros(192, dtype=np.float32)
    ortho_vec[1] = 1.0

    campp = _DeterministicTestCAMPP(base_vec)
    store = VoiceTemplateStore(tmp_path / "verify.sqlite3")
    cfg = Settings(
        verify_reject_threshold=0.38,
        verify_accept_threshold=0.62,
        store_db_path=tmp_path / "verify.sqlite3",
    )
    pipeline = DriverVoiceVerificationPipeline(
        settings=cfg,
        filter_model=_AlwaysPassFilter(),
        vad_adapter=OfflineAcousticVAD(),
        campp_adapter=campp,
        review_llm=MockReviewLLMClient(),
        store=store,
        use_calibrated_thresholds=False,
    )

    assert pipeline.classify_cosine_score(0.379999) == "REJECT_MISMATCH"
    assert pipeline.classify_cosine_score(0.38) == "MANUAL_REVIEW"
    assert pipeline.classify_cosine_score(0.619999) == "MANUAL_REVIEW"
    assert pipeline.classify_cosine_score(0.62) == "ACCEPT_MATCH"

    drv = build_speaker_profile("DRV-U1", "driver", seed=11)
    wav = synthesize_segment_waveform(drv, segment_seed=12, duration_sec=3.0)
    enroll = pipeline.enroll_driver_from_waveforms("DRV-U1", [wav])
    assert enroll.embedding_dim == 192
    assert enroll.template_version == 1
    orig_tmpl, orig_ver = store.get_template("DRV-U1")  # type: ignore[misc]

    # 1. 低于 0.38 -> REJECT_MISMATCH
    campp.set_vector(0.25 * base_vec + np.sqrt(1.0 - 0.25**2) * ortho_vec)
    r_low = pipeline.verify_segment_waveform(driver_id="DRV-U1", waveform=wav)
    assert r_low.decision == "REJECT_MISMATCH"
    assert r_low.template_updated is False

    # 2. 落在 [0.38, 0.62) -> MANUAL_REVIEW，生成工单且严格不自动写入模板
    campp.set_vector(0.50 * base_vec + np.sqrt(1.0 - 0.50**2) * ortho_vec)
    r_mid = pipeline.verify_segment_waveform(driver_id="DRV-U1", waveform=wav)
    assert r_mid.decision == "MANUAL_REVIEW"
    assert r_mid.template_updated is False
    assert r_mid.review_ticket_id is not None

    after_tmpl, after_ver = store.get_template("DRV-U1")  # type: ignore[misc]
    assert after_ver == orig_ver
    assert np.allclose(after_tmpl, orig_tmpl)

    # 3. 达到 0.62 -> ACCEPT_MATCH
    campp.set_vector(0.80 * base_vec + np.sqrt(1.0 - 0.80**2) * ortho_vec)
    r_high = pipeline.verify_segment_waveform(driver_id="DRV-U1", waveform=wav)
    assert r_high.decision == "ACCEPT_MATCH"
    assert r_high.template_updated is False


def test_eer_and_dual_threshold_metrics() -> None:
    rng = np.random.default_rng(7)
    same = rng.normal(0.78, 0.08, size=500)
    diff = rng.normal(0.22, 0.12, size=2000)
    scores = np.concatenate([same, diff])
    labels = np.concatenate([np.ones(500), np.zeros(2000)])

    eer, _ = compute_eer(scores, labels)
    assert eer < 0.02
    res = evaluate_dual_thresholds(scores, labels, reject_threshold=0.38, accept_threshold=0.62)
    assert res.far_at_accept_pct < 1.0
    assert res.manual_review_rate_pct > 0.0


def test_fastapi_enroll_verify_and_review_workflow(tmp_path: Path) -> None:
    base_vec = np.zeros(192, dtype=np.float32)
    base_vec[0] = 1.0
    ortho_vec = np.zeros(192, dtype=np.float32)
    ortho_vec[1] = 1.0

    campp = _DeterministicTestCAMPP(base_vec)
    cfg = Settings(store_db_path=tmp_path / "api_test.sqlite3")
    pipe = DriverVoiceVerificationPipeline(
        settings=cfg,
        filter_model=_AlwaysPassFilter(),
        vad_adapter=OfflineAcousticVAD(),
        campp_adapter=campp,
        review_llm=MockReviewLLMClient(),
        store=VoiceTemplateStore(cfg.store_db_path),
        use_calibrated_thresholds=False,
    )
    app = create_app(settings=cfg, pipeline=pipe)

    drv = build_speaker_profile("DRV-API", "driver", seed=55)
    wav = synthesize_segment_waveform(drv, segment_seed=56, duration_sec=2.5)
    wav_path = tmp_path / "drv.wav"
    write_wav_pcm16(wav_path, wav, sample_rate=16000)
    wav_bytes = wav_path.read_bytes()

    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").json()["ready"] is True

        enr = client.post(
            "/api/v1/drivers/enroll",
            data={"driver_id": "DRV-API"},
            files=[("files", ("drv.wav", wav_bytes, "audio/wav"))],
        )
        assert enr.status_code == 200
        assert enr.json()["embedding_dim"] == 192

        # 触发灰区复核并验证复核队列接口与结案接口
        campp.set_vector(0.51 * base_vec + np.sqrt(1.0 - 0.51**2) * ortho_vec)
        ver = client.post(
            "/api/v1/verify/recording",
            data={"driver_id": "DRV-API"},
            files={"file": ("trip.wav", wav_bytes, "audio/wav")},
        )
        assert ver.status_code == 200
        assert ver.json()["overall_decision"] == "MANUAL_REVIEW"

        pending = client.get("/api/v1/reviews?status=PENDING").json()
        assert len(pending) >= 1
        tid = pending[0]["ticket_id"]

        resolved = client.post(
            f"/api/v1/reviews/{tid}/resolve",
            json={"resolution": "CONFIRMED_MATCH", "reviewer_id": "auditor_01"},
        )
        assert resolved.status_code == 200
        assert resolved.json()["status"] == "CONFIRMED_MATCH"
        assert pipe.store.get_template("DRV-API")[1] == 1
        repeated = client.post(
            f"/api/v1/reviews/{tid}/resolve",
            json={"resolution": "CONFIRMED_MISMATCH", "reviewer_id": "auditor_02"},
        )
        assert repeated.status_code == 409
        invalid = client.post(
            "/api/v1/verify/recording",
            data={"driver_id": "DRV-API", "overlap_intervals": '[{"start_sec":1,"end_sec":0.9}]'},
            files={"file": ("trip.wav", wav_bytes, "audio/wav")},
        )
        assert invalid.status_code == 422
        excluded = client.post(
            "/api/v1/verify/recording",
            data={"driver_id": "DRV-API", "overlap_intervals": '[{"start_sec":0,"end_sec":2.5}]'},
            files={"file": ("trip.wav", wav_bytes, "audio/wav")},
        )
        assert excluded.status_code == 200
        # bug57：全 overlap 区分 ALL_OVERLAP 原因码，降级人工复核并建单
        assert excluded.json()["excluded_overlap_count"] == 1
        assert excluded.json()["overall_decision"] == "MANUAL_REVIEW"
        assert "ALL_OVERLAP" in excluded.json()["segments"][0]["review_note"]
        assert len(pipe.store.list_review_tickets()) == 1


def test_silent_input_does_not_enter_speaker_verification(tmp_path: Path) -> None:
    campp = _DeterministicTestCAMPP(np.ones(192, np.float32))
    pipe = DriverVoiceVerificationPipeline(
        settings=Settings(store_db_path=tmp_path / "silent.db"),
        vad_adapter=OfflineAcousticVAD(),
        filter_model=_AlwaysPassFilter(),
        campp_adapter=campp,
        review_llm=MockReviewLLMClient(),
        use_calibrated_thresholds=False,
    )
    pipe.store.enroll_driver("drv", [np.ones(192)], encoder_id=campp.encoder_id)
    silent = tmp_path / "silence.wav"
    write_wav_pcm16(silent, np.zeros(48000, dtype=np.float32), sample_rate=16000)
    result = pipe.verify_segment_file(driver_id="drv", audio_path=silent)
    assert result.decision == "FILTERED_NON_TARGET"
    assert result.cosine_similarity is None
    assert not pipe.store.list_review_tickets()


def test_template_cannot_cross_encoder_versions(tmp_path: Path) -> None:
    import pytest

    from driver_voice_verify.exceptions import AudioValidationError

    store = VoiceTemplateStore(tmp_path / "templates.db")
    store.enroll_driver("drv", [np.ones(192)], encoder_id="campp_onnx:A")
    with pytest.raises(AudioValidationError, match="注册模板"):
        store.get_template("drv", encoder_id="campp_onnx:B")
    with pytest.raises(AudioValidationError, match="192"):
        store.enroll_driver("drv", [np.ones(256)], encoder_id="campp_onnx:B")
    assert store.get_template("drv", encoder_id="campp_onnx:A")[1] == 1
