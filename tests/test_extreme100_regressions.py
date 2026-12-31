"""XiangMu 极限情况 100 条回归测试（条目编号见函数名）。"""

from __future__ import annotations

import gzip
import json
import sqlite3
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from driver_voice_verify.adapters.camplusplus import (
    TotalDeadlineExceededError,
    _checked_log_mel,
    _external_data_files,
    _unit_vector,
    post_json_limited,
)
from driver_voice_verify.adapters.review_llm import OpenAICompatibleReviewLLMClient
from driver_voice_verify.adapters.vad import OfflineAcousticVAD
from driver_voice_verify.audio.features import extract_log_mel
from driver_voice_verify.audio.ffmpeg_decoder import decode_audio_bytes
from driver_voice_verify.audio.intervals import _split
from driver_voice_verify.config import Settings
from driver_voice_verify.data.corpus import _normalized_path_key
from driver_voice_verify.data.dataset import (
    LogMelFilterDataset,
    build_balanced_sampler,
)
from driver_voice_verify.exceptions import (
    AudioValidationError,
    ModelLoadError,
    TemplateDataError,
)
from driver_voice_verify.logging_utils import redact as _redact
from driver_voice_verify.models.tiny_audio_cnn import TinyAudioCNN
from driver_voice_verify.verification.calibrator import (
    load_calibrated_thresholds,
)
from driver_voice_verify.verification.template_store import VoiceTemplateStore
from driver_voice_verify.verification.trip_review import TripReviews


def test_01_vad_noise_dc_burst_not_speech() -> None:
    vad = OfflineAcousticVAD()
    rng = np.random.default_rng(0)
    assert vad.detect_speech(rng.normal(0, 0.2, 80000).astype(np.float32), sample_rate=16000) == []
    assert vad.detect_speech(np.full(80000, 0.2, np.float32), sample_rate=16000) == []
    burst = np.zeros(80000, np.float32)
    t = np.arange(4800) / 16000
    burst[:4800] = 0.4 * np.sin(2 * np.pi * 200 * t)
    assert vad.detect_speech(burst, sample_rate=16000) == []


def test_07_validate_assignment() -> None:
    cfg = Settings(_env_file=None)
    with pytest.raises((ValueError, RuntimeError)):
        cfg.verify_accept_threshold = 2.0


def test_30_31_config_url_and_secret_uniqueness() -> None:
    with pytest.raises((ValueError, RuntimeError)):
        Settings(_env_file=None, campp_endpoint_url="https://user:pw@example.com/x")
    with pytest.raises((ValueError, RuntimeError)):
        Settings(_env_file=None, campp_endpoint_url="https://example.com:99999/x")
    with pytest.raises((ValueError, RuntimeError)):
        Settings(
            _env_file=None,
            api_auth_token="same-token-value-123456",
            reviewer_api_token="same-token-value-123456",
        )


def test_32_single_char_ids() -> None:
    import re

    from driver_voice_verify.api.app import DRIVER_ID_PATTERN

    assert re.fullmatch(DRIVER_ID_PATTERN, "A")


def test_29_log_redaction_punctuation_token() -> None:
    out = _redact("Authorization: Bearer abc!#$%*def end")
    assert "abc" not in out


def test_68_split_interval_tail_covered() -> None:
    parts = [(s/10, e/10) for s, e in _split(0, 100, 4, 30)]
    assert parts[-1][1] == pytest.approx(10.0)
    assert all(e - s >= 0.4 for s, e in parts)


def test_70_decode_bytes_type_checks() -> None:
    with pytest.raises(AudioValidationError):
        decode_audio_bytes("not-bytes", filename="x.wav")  # type: ignore[arg-type]
    with pytest.raises(AudioValidationError):
        decode_audio_bytes(b"1234", filename="")


def test_37_unit_vector_extreme_and_bad_types() -> None:
    vec = np.full(192, 1e-30)
    out = _unit_vector(vec)
    assert abs(float(np.linalg.norm(out)) - 1.0) < 1e-5
    with pytest.raises(ModelLoadError):
        _unit_vector({"a": 1})
    with pytest.raises(ModelLoadError):
        _unit_vector(np.array(["x"] * 192))


def test_79_log_mel_mismatch_rejected() -> None:
    wav = (0.3 * np.sin(2 * np.pi * 200 * np.arange(48000) / 16000)).astype(np.float32)
    other = extract_log_mel(np.zeros(48000, np.float32))
    with pytest.raises(ValueError):
        _checked_log_mel(wav, other, sample_rate=16000)


def test_18_57_external_data_structured(tmp_path: Path) -> None:
    # 无关 .data 不进清单；不存在引用的空图返回空
    model = tmp_path / "model.onnx"
    model.write_bytes(b"\x08\x01")
    (tmp_path / "unrelated.data").write_bytes(b"x")
    assert _external_data_files(model) == []


def test_14_76_gzip_truncated_and_multivalue(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    payload = json.dumps({"ok": True}).encode()
    gz = gzip.compress(payload)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=gz[:-5], headers={"Content-Encoding": "gzip"}
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=transport, **{
            k: v for k, v in kw.items() if k != "trust_env"
        })
    )
    with pytest.raises((ValueError, RuntimeError)):
        post_json_limited(
            "http://x.test/", headers={}, payload={},
            timeout_seconds=5, max_response_bytes=10000,
        )


def test_13_total_deadline_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        time.sleep(2)
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: real_client(transport=transport, **{
            k: v for k, v in kw.items() if k != "trust_env"
        })
    )
    start = time.monotonic()
    with pytest.raises(TotalDeadlineExceededError):
        post_json_limited(
            "http://x.test/", headers={}, payload={},
            timeout_seconds=0.3, max_response_bytes=10000,
        )
    assert time.monotonic() - start < 1.5


def test_81_review_llm_base_url_normalized() -> None:
    client = OpenAICompatibleReviewLLMClient(
        base_url="http://127.0.0.1:9/v1/chat/completions",
        api_key="k", model="m", timeout_seconds=0.2,
    )
    assert client._base_url.endswith("/v1")


def test_19_54_55_template_store_guards(tmp_path: Path) -> None:
    store = VoiceTemplateStore(tmp_path / "t.db")
    with pytest.raises(AudioValidationError):
        store.enroll_driver("D1", [np.ones((192, 1))], encoder_id="e")
    store.enroll_driver("D1", [np.full(192, 1e30)], encoder_id="e")
    vec, _ = store.get_template("D1", encoder_id="e")
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5
    with sqlite3.connect(tmp_path / "t.db") as conn:
        conn.execute(
            "UPDATE driver_templates SET embedding_json = ? WHERE driver_id='D1'",
            ("x" * 70000,),
        )
    with pytest.raises(TemplateDataError):
        store.get_template("D1", encoder_id="e")


def test_52_db_symlink_rejected(tmp_path: Path) -> None:
    target = tmp_path / "real.db"
    target.touch()
    link = tmp_path / "link.db"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        VoiceTemplateStore(link)
    with pytest.raises(ValueError):
        TripReviews(link)


def test_83_retention_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        VoiceTemplateStore(tmp_path / "a.db", deletion_audit_retention_days=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        VoiceTemplateStore(tmp_path / "b.db", deletion_audit_retention_days=10**9)


def test_23_resolve_invalid_first(tmp_path: Path) -> None:
    store = VoiceTemplateStore(tmp_path / "t.db")
    ticket = store.create_review_ticket(
        driver_id="D1", cosine_similarity=0.5, natural_speech_prob=0.9, ai_note="n"
    )
    with pytest.raises(AudioValidationError):
        store.resolve_review_ticket(
            ticket_id=ticket.ticket_id, resolution="BOGUS", reviewer_id="r1"
        )
    assert store.list_review_tickets()[0].status == "PENDING"


def test_08_26_trip_state_consistency_and_readonly_pending(tmp_path: Path) -> None:
    path = tmp_path / "cases.db"
    store = TripReviews(path)
    store.open(
        trip_id="T1", driver_id="D1", trigger="passenger_report", risk_ref="R1",
        audio_ref=None, result=None, encoder="e", thresholds=(0.38, 0.62),
    )
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE trip_reviews SET state='quarantined' WHERE trip_id='T1'")
    items, total = store.pending(10)
    assert total == 0 and items == []
    with sqlite3.connect(path) as conn:
        state = conn.execute(
            "SELECT state FROM trip_reviews WHERE trip_id='T1'"
        ).fetchone()[0]
    assert state == "quarantined"  # pending 只读，未改写


def test_41_threshold_file_validation(tmp_path: Path) -> None:
    bad = tmp_path / "thr.json"
    bad.write_text(json.dumps(["not", "dict"]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_calibrated_thresholds(bad, encoder_id="e")
    bad.write_text(
        json.dumps({
            "source_split": "cal", "encoder_id": "e",
            "reject_threshold": "0.38", "accept_threshold": 0.62,
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_calibrated_thresholds(bad, encoder_id="e")


def test_44_path_key_normalization() -> None:
    assert _normalized_path_key("A\\B.wav") == _normalized_path_key("a/b.wav")
    assert _normalized_path_key("./a.wav") == _normalized_path_key("a.wav")


def test_88_sampler_huge_label() -> None:
    with pytest.raises(ValueError):
        build_balanced_sampler(np.array([0, 1, 10**9]))


def test_89_augment_index_epoch_deterministic() -> None:
    feats = np.random.default_rng(0).normal(size=(4, 64, 149)).astype(np.float32)
    labels = np.array([0, 1, 0, 1])
    ds = LogMelFilterDataset(feats, labels, augment=True, seed=7)
    ds.set_epoch(1)
    first = ds[2][0]
    _ = ds[0]
    _ = ds[1]
    assert np.array_equal(first.numpy(), ds[2][0].numpy())


def test_93_num_classes_guard() -> None:
    model = TinyAudioCNN(num_classes=3)
    with pytest.raises(ValueError):
        model.predict_natural_speech_prob(__import__("torch").zeros(1, 1, 64, 149))


def test_95_extract_embeddings_indices() -> None:
    from driver_voice_verify.evaluation.segments import extract_embeddings

    campp = SimpleNamespace(mode="m", encoder_id="e", requires_waveform=False)
    out = extract_embeddings(campp, Path("."), [], np.empty((0, 64, 149)), [])
    assert out.shape == (0, 192)
    with pytest.raises(ValueError):
        extract_embeddings(campp, Path("."), [], np.empty((0, 64, 149)), [0, 0])


def test_39_eval_forward_parallel() -> None:
    import torch

    model = TinyAudioCNN().eval()
    x = torch.zeros(1, 1, 64, 149)
    errors: list[Exception] = []

    def run() -> None:
        try:
            for _ in range(3):
                model(x)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=30)
    assert not errors
    assert all(not th.is_alive() for th in threads)


def test_63_prepare_profile_backslash(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_models", Path(__file__).parents[1] / "scripts" / "prepare_models.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = tmp_path / ".env"
    module.write_profile(tmp_path / "back\\slash", env)
    assert "back\\\\slash" in env.read_text(encoding="utf-8")


def test_77_benchmark_composition_strict(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "benchmark_speech", Path(__file__).parents[1] / "scripts" / "benchmark_speech.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "speech_manifest.json").write_text(
        json.dumps([{"purpose": "benchmark", "truncated": "false"}]), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        module.sample_composition(tmp_path)
