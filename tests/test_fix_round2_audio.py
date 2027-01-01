"""第二轮审计 52-77 条回归测试：适配器/音频/模型/流水线。"""

from __future__ import annotations

import gzip
import json
import logging
import threading
import time
import wave
from fractions import Fraction
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from driver_voice_verify.adapters import (
    CAMPlusPlusAdapter,
    EndpointCAMPlusPlusAdapter,
    LocalCAMPlusPlusMockAdapter,
    MockReviewLLMClient,
    OfflineAcousticVAD,
    OpenAICompatibleReviewLLMClient,
    SileroOnnxVAD,
)
from driver_voice_verify.adapters.camplusplus import _model_id
from driver_voice_verify.audio.features import (
    build_mel_filterbank,
    extract_log_mel,
    spec_augment,
)
from driver_voice_verify.audio.ffmpeg_decoder import (
    decode_audio_bytes,
    decode_audio_with_ffmpeg,
    decode_audio_with_metadata,
)
from driver_voice_verify.audio.intervals import _split, verification_windows
from driver_voice_verify.audio.synth import (
    SpeakerAcousticProfile,
    build_speaker_profile,
    synthesize_segment_waveform,
)
from driver_voice_verify.config import Settings
from driver_voice_verify.exceptions import (
    AudioDecodeError,
    AudioValidationError,
    ModelLoadError,
)
from driver_voice_verify.models import LightCAMPlusPlusEncoder, TinyAudioCNN, save_fp32_checkpoint
from driver_voice_verify.schemas import SpeechInterval
from driver_voice_verify.verification.pipeline import DriverVoiceVerificationPipeline
from driver_voice_verify.verification.template_store import VoiceTemplateStore

SR = 16000


def _sine(seconds: float, *, freq: float = 220.0, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


class _PassFilter(TinyAudioCNN):
    def predict_natural_speech_prob(self, log_mel_tensor):  # type: ignore[override]
        return torch.full((log_mel_tensor.shape[0],), 0.95)


class _StubCAMPP(CAMPlusPlusAdapter):
    def __init__(self, vec: np.ndarray, *, mode: str = "test_stub") -> None:
        self.mode = mode
        self.encoder_id = "stub:1"
        self.embedding_dim = 192
        self._vec = (vec / np.linalg.norm(vec)).astype(np.float32)
        self.seen_waveform_len: int | None = None

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        return self._vec

    def extract_waveform(self, waveform, *, sample_rate=16000, log_mel=None):  # type: ignore[override]
        self.seen_waveform_len = len(waveform)
        return self._vec


def _pipeline(
    tmp_path: Path, campp: CAMPlusPlusAdapter, **kwargs
) -> DriverVoiceVerificationPipeline:
    store = VoiceTemplateStore(tmp_path / "store.sqlite3")
    pipe = DriverVoiceVerificationPipeline(
        settings=Settings(_env_file=None, store_db_path=tmp_path / "store.sqlite3"),
        filter_model=_PassFilter(),
        vad_adapter=kwargs.pop("vad_adapter", OfflineAcousticVAD()),
        campp_adapter=campp,
        review_llm=kwargs.pop("review_llm", MockReviewLLMClient()),
        store=store,
        use_calibrated_thresholds=False,
    )
    return pipe


def _basis() -> np.ndarray:
    vec = np.zeros(192, dtype=np.float32)
    vec[0] = 1.0
    return vec


# ---------------------------------------------------------------- HTTP 服务桩


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    routes: dict[str, object] = {}

    def log_message(self, *args):  # noqa: ANN002
        pass

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("content-length") or 0)
        if length:
            self.rfile.read(length)
        action = self.routes[self.path]
        action(self)  # type: ignore[operator]


@pytest.fixture()
def http_server(monkeypatch: pytest.MonkeyPatch):
    # 本机代理环境变量的 NO_PROXY 含 httpx 无法解析的条目，且本地桩服务不应走代理
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")

    class _Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):  # 客户端中止慢滴/超大响应属预期
            pass

    server = _Server(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Handler.routes = {}
    yield f"http://127.0.0.1:{server.server_address[1]}", _Handler.routes
    server.shutdown()
    server.server_close()


def _send_json(handler: BaseHTTPRequestHandler, payload: object) -> None:
    body = json.dumps(payload).encode()
    handler.send_response(200)
    handler.send_header("content-type", "application/json")
    handler.send_header("content-length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _send_slow_drip(handler: BaseHTTPRequestHandler) -> None:
    handler.send_response(200)
    handler.send_header("content-type", "application/json")
    handler.send_header("transfer-encoding", "chunked")
    handler.end_headers()
    try:
        for _ in range(100):
            chunk = b"x" * 64
            handler.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            handler.wfile.flush()
            time.sleep(0.15)
        handler.wfile.write(b"0\r\n\r\n")
    except (BrokenPipeError, ConnectionResetError):
        pass


def _send_oversized(handler: BaseHTTPRequestHandler) -> None:
    body = json.dumps({"embedding": [0.1] * 200000}).encode()
    handler.send_response(200)
    handler.send_header("content-type", "application/json")
    handler.send_header("transfer-encoding", "chunked")
    handler.end_headers()
    try:
        for i in range(0, len(body), 65536):
            chunk = body[i : i + 65536]
            handler.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
            handler.wfile.flush()
        handler.wfile.write(b"0\r\n\r\n")
    except (BrokenPipeError, ConnectionResetError):
        pass


# ---------------------------------------------------------------- 52/53


def test_52_enroll_prohibited_during_fallback_and_legacy_template_reenroll(
    tmp_path: Path,
) -> None:
    fallback = LocalCAMPlusPlusMockAdapter(checkpoint_path=None)
    endpoint = EndpointCAMPlusPlusAdapter(
        endpoint_url="http://127.0.0.1:19998/embed",
        fallback=fallback,
        timeout_seconds=0.5,
    )
    pipe = _pipeline(tmp_path, endpoint)
    with pytest.raises(ModelLoadError, match="重新注册"):
        pipe.enroll_driver_from_waveforms("D1", [_sine(2.0)])
    assert pipe.store.get_template("D1", encoder_id=endpoint.primary_encoder_id) is None

    # 降级期间注册的旧模板：主服务恢复后明确报错并给出重注册路径
    pipe.store.enroll_driver("D2", [_basis()], encoder_id=fallback.encoder_id)
    with pytest.raises(ModelLoadError, match="重新注册"):
        pipe.verify_segment_waveform(driver_id="D2", waveform=_sine(2.0))


def test_53_fallback_score_downgraded_to_manual_review(tmp_path: Path) -> None:
    campp = _StubCAMPP(_basis(), mode="local_mock_fallback")
    pipe = _pipeline(tmp_path, campp)
    pipe.store.enroll_driver("D1", [_basis()], encoder_id=campp.encoder_id)
    result = pipe.verify_segment_waveform(driver_id="D1", waveform=_sine(2.0))
    assert result.cosine_similarity == pytest.approx(1.0)
    assert result.decision == "MANUAL_REVIEW"  # 不套主阈值判 ACCEPT
    assert result.review_note is not None and "FALLBACK_SCORE" in result.review_note
    assert result.review_ticket_id is not None


# ---------------------------------------------------------------- 54/60/65


def _write_aac(path: Path, segments: list[tuple[int, np.ndarray, str]]) -> None:
    import av

    with av.open(str(path), "w") as container:
        streams = []
        for _, _, layout in segments:
            stream = container.add_stream("aac", rate=SR)
            stream.codec_context.layout = layout
            streams.append(stream)
        for stream, (pts, arr, layout) in zip(streams, segments, strict=True):
            frame = av.AudioFrame.from_ndarray(arr, format="s16", layout=layout)
            frame.sample_rate = SR
            frame.pts = pts
            frame.time_base = Fraction(1, SR)
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)


def test_54_pts_gap_inserted_as_silence(tmp_path: Path) -> None:
    path = tmp_path / "gap.m4a"
    seg = (_sine(0.5) * 32767).astype(np.int16).reshape(1, -1)
    # 第二段 pts 在 1.0s，第一段只到 0.5s，中间 0.5s 间隙
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("aac", rate=SR)
        stream.codec_context.layout = "mono"
        for pts in (0, SR):
            frame = av.AudioFrame.from_ndarray(seg, format="s16", layout="mono")
            frame.sample_rate = SR
            frame.pts = pts
            frame.time_base = Fraction(1, SR)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    wav = decode_audio_with_ffmpeg(path, backend="pyav", allow_fallback=False)
    assert len(wav) / SR == pytest.approx(1.5, abs=0.05)
    middle = wav[int(0.65 * SR) : int(0.95 * SR)]
    assert float(np.sqrt(np.mean(middle**2))) < 0.01


def test_60_multi_track_warns_and_picks_default(tmp_path: Path, caplog) -> None:
    path = tmp_path / "two.m4a"
    mono = (_sine(2.0, amp=0.05) * 32767).astype(np.int16).reshape(1, -1)
    one = (_sine(2.0, freq=440.0, amp=0.5) * 32767).astype(np.int16)
    stereo = np.stack([one, one], axis=1).reshape(1, -1)
    _write_aac(path, [(0, mono, "mono"), (0, stereo, "stereo")])
    # The application's redacting package handler intentionally disables propagation.
    # Capture this synthetic decoder warning at its source in both isolated and full runs.
    audio_logger = logging.getLogger("driver_voice_verify.audio.ffmpeg")
    audio_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.WARNING, logger=audio_logger.name):
            wav = decode_audio_with_ffmpeg(path, backend="pyav", allow_fallback=False)
    finally:
        audio_logger.removeHandler(caplog.handler)
    assert any(
        record.name == audio_logger.name
        and record.levelno == logging.WARNING
        and "2 条音轨" in record.getMessage()
        for record in caplog.records
    )
    assert float(np.sqrt(np.mean(wav**2))) < 0.1  # default 轨（安静单声道）


def test_65_empty_waveform_decode_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.wav"
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(b"")
    with pytest.raises(AudioDecodeError):
        decode_audio_with_ffmpeg(path, backend="pyav", allow_fallback=False)


# ---------------------------------------------------------------- 55/61/75


class _FakeInput:
    def __init__(self, name: str, shape: list, type_: str = "tensor(float)") -> None:
        self.name, self.shape, self.type = name, shape, type_


class _FakeSession:
    def __init__(self, *, state_shape: list, probe_error: bool = False) -> None:
        self._state_shape = state_shape
        self._probe_error = probe_error

    def get_inputs(self):
        return [
            _FakeInput("input", [1, 576]),
            _FakeInput("state", self._state_shape),
            _FakeInput("sr", [], "tensor(int64)"),
        ]

    def get_outputs(self):
        return [_FakeInput("output", [1, 1]), _FakeInput("stateN", [2, 1, 128])]

    def run(self, _outputs, _inputs):
        if self._probe_error:
            raise RuntimeError("异形模型跑不通")
        return [np.array([[0.1]], dtype=np.float32), np.zeros((2, 1, 128), dtype=np.float32)]


def test_silero_dynamic_metadata_still_requires_a_valid_probe(tmp_path: Path, monkeypatch) -> None:
    import onnxruntime as ort

    class DynamicSession(_FakeSession):
        def get_inputs(self):
            return [
                _FakeInput("input", [None, None]),
                _FakeInput("state", [2, None, 128]),
                _FakeInput("sr", [], "tensor(int64)"),
            ]

        def get_outputs(self):
            return [_FakeInput("output", [None, 1]), _FakeInput("stateN", [None, None, None])]

    model = tmp_path / "dynamic.onnx"
    model.write_bytes(b"fixture")
    session = DynamicSession(state_shape=[2, None, 128])
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: session)
    assert SileroOnnxVAD(model, strict=True).mode == "silero_onnx"

    # 输出元数据里看不出状态宽度。运行时返回64维状态仍须拒绝。
    monkeypatch.setattr(
        session, "run", lambda *_: [np.array([[0.1]]), np.zeros((2, 1, 64), dtype=np.float32)]
    )
    with pytest.raises(ModelLoadError):
        SileroOnnxVAD(model, strict=True)


def test_55_silero_shape_and_probe_validated_at_load(tmp_path: Path, monkeypatch) -> None:
    import onnxruntime as ort

    model = tmp_path / "vad.onnx"
    model.write_bytes(b"fake")
    monkeypatch.setattr(
        ort, "InferenceSession", lambda *a, **k: _FakeSession(state_shape=[2, 1, 64])
    )
    vad = SileroOnnxVAD(model)
    assert vad.mode == "offline_mock_fallback"
    with pytest.raises(ModelLoadError):
        SileroOnnxVAD(model, strict=True)

    monkeypatch.setattr(
        ort,
        "InferenceSession",
        lambda *a, **k: _FakeSession(state_shape=[2, 1, 128], probe_error=True),
    )
    assert SileroOnnxVAD(model).mode == "offline_mock_fallback"

    monkeypatch.setattr(
        ort, "InferenceSession", lambda *a, **k: _FakeSession(state_shape=[2, 1, 128])
    )
    assert SileroOnnxVAD(model).mode == "silero_onnx"


def test_61_offline_vad_short_segment_not_rounded_away() -> None:
    vad = OfflineAcousticVAD()
    intervals = vad.detect_speech(_sine(0.41), sample_rate=SR)
    assert intervals and intervals[0].end_sec >= 0.40


def test_75_vad_param_contract(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frame_ms"):
        OfflineAcousticVAD(frame_ms=0)
    with pytest.raises(ValueError, match="max_segment_sec"):
        OfflineAcousticVAD(min_speech_sec=0.4, max_segment_sec=0.3)
    capped = OfflineAcousticVAD(max_segment_sec=1.0).detect_speech(_sine(3.36), sample_rate=SR)
    assert capped and all(iv.end_sec - iv.start_sec <= 1.001 for iv in capped)
    # fallback 委托前先校验采样率
    vad = SileroOnnxVAD(tmp_path / "missing.onnx")
    assert vad.mode == "offline_mock_fallback"
    with pytest.raises(AudioValidationError):
        vad.detect_speech(_sine(1.0), sample_rate=44100)


# ---------------------------------------------------------------- 56/57/59/64


def test_56_evidence_window_unified_and_timestamps_honest(tmp_path: Path) -> None:
    campp = _StubCAMPP(_basis())
    pipe = _pipeline(tmp_path, campp)
    pipe.store.enroll_driver("D1", [_basis()], encoder_id=campp.encoder_id)
    result = pipe.verify_segment_waveform(
        driver_id="D1", waveform=_sine(10.0), start_sec=0.0, end_sec=10.0
    )
    assert campp.seen_waveform_len == 48000
    assert result.start_sec == pytest.approx(3.5)
    assert result.end_sec == pytest.approx(6.5)


def test_57_no_window_reason_codes(tmp_path: Path) -> None:
    campp = _StubCAMPP(_basis())
    vad = SimpleNamespace(
        mode="stub",
        detect_speech=lambda _w, sample_rate=SR: [SpeechInterval(start_sec=0.0, end_sec=2.0)],
    )
    pipe = _pipeline(tmp_path, campp, vad_adapter=vad)
    pipe.store.enroll_driver("D1", [_basis()], encoder_id=campp.encoder_id)

    too_short = pipe._verify_recording("D1", _sine(0.2), overlaps=[], create_review_ticket=True)
    assert too_short.overall_decision == "MANUAL_REVIEW"
    assert too_short.segments[0].review_note.startswith("TOO_SHORT")
    assert too_short.segments[0].review_ticket_id is not None

    all_overlap = pipe._verify_recording(
        "D1",
        _sine(2.5),
        overlaps=[SpeechInterval(start_sec=0.0, end_sec=2.0)],
        create_review_ticket=True,
    )
    assert all_overlap.overall_decision == "MANUAL_REVIEW"
    assert all_overlap.segments[0].review_note.startswith("ALL_OVERLAP")
    assert all_overlap.segments[0].review_ticket_id is not None

    pipe.vad = OfflineAcousticVAD()
    silence = pipe._verify_recording(
        "D1", np.zeros(3 * SR, dtype=np.float32), overlaps=[], create_review_ticket=True
    )
    assert silence.overall_decision == "FILTERED_NON_TARGET"
    assert silence.segments[0].review_note.startswith("NO_SPEECH_DETECTED")
    assert silence.segments[0].review_ticket_id is None


def test_59_waveform_contract_enforced(tmp_path: Path) -> None:
    campp = _StubCAMPP(_basis())
    pipe = _pipeline(tmp_path, campp)
    pipe.store.enroll_driver("D1", [_basis()], encoder_id=campp.encoder_id)
    with pytest.raises(AudioValidationError, match="dtype"):
        pipe.verify_segment_waveform(driver_id="D1", waveform=(_sine(1.0) * 32767).astype(np.int16))
    with pytest.raises(AudioValidationError, match="幅度"):
        pipe.verify_segment_waveform(driver_id="D1", waveform=_sine(1.0, amp=2.0))
    with pytest.raises(AudioValidationError, match="复数"):
        pipe.verify_segment_waveform(driver_id="D1", waveform=_sine(1.0).astype(np.complex64))
    with pytest.raises(AudioValidationError, match="采样率"):
        pipe.verify_segment_waveform(driver_id="D1", waveform=_sine(1.0), sample_rate=44100)
    with pytest.raises(AudioValidationError):
        OfflineAcousticVAD().detect_speech(_sine(1.0), sample_rate=44100)
    with pytest.raises(AudioValidationError):
        extract_log_mel((_sine(1.0) * 32767).astype(np.int16))


def test_64_summary_uses_request_local_modes(tmp_path: Path) -> None:
    class _MutatingCAMPP(_StubCAMPP):
        def extract_waveform_with_meta(self, waveform, *, sample_rate=16000, log_mel=None):
            self.mode = "mutated_by_concurrent_request"
            return self._vec, "stub_mode", self.encoder_id

    class _MutatingLLM(MockReviewLLMClient):
        def generate_review_note_with_source(self, **kwargs):
            self.mode = "mutated_by_concurrent_request"
            return "复核说明", "stub_llm_mode"

    mid = _basis().copy()
    mid[1] = 1.0
    campp = _MutatingCAMPP(mid)  # cosine ~0.707 -> MANUAL? 0.707>=0.62 accept; use 0.5 mix
    campp._vec = (0.5 * _basis() + np.sqrt(0.75) * np.eye(192, dtype=np.float32)[1]).astype(
        np.float32
    )
    pipe = _pipeline(tmp_path, campp, review_llm=_MutatingLLM())
    pipe.store.enroll_driver("D1", [_basis()], encoder_id=campp.encoder_id)
    recording = pipe._verify_recording("D1", _sine(2.0), overlaps=[], create_review_ticket=True)
    assert recording.campp_mode == "stub_mode"
    assert recording.review_llm_mode == "stub_llm_mode"


# ---------------------------------------------------------------- 58/63/76


def test_58_slow_drip_total_deadline(http_server) -> None:
    base, routes = http_server
    routes["/embed"] = _send_slow_drip
    routes["/v1/chat/completions"] = _send_slow_drip
    endpoint = EndpointCAMPlusPlusAdapter(endpoint_url=f"{base}/embed", timeout_seconds=0.5)
    start = time.monotonic()
    with pytest.raises(ModelLoadError):
        endpoint.extract_embedding(np.zeros((64, 10), dtype=np.float32))
    assert time.monotonic() - start < 2.0

    llm = OpenAICompatibleReviewLLMClient(base_url=f"{base}/v1", api_key="", model="m", timeout_seconds=0.5)
    start = time.monotonic()
    note, mode = llm.generate_review_note_with_source(
        driver_id="D1",
        cosine_similarity=0.5,
        natural_speech_prob=0.9,
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    assert mode == "mock_fallback" and note
    assert time.monotonic() - start < 2.0


def test_63_oversized_response_streaming_cap(http_server) -> None:
    base, routes = http_server
    routes["/embed"] = _send_oversized
    routes["/v1/chat/completions"] = _send_oversized
    endpoint = EndpointCAMPlusPlusAdapter(
        endpoint_url=f"{base}/embed", timeout_seconds=5.0, max_response_bytes=10_000
    )
    with pytest.raises(ModelLoadError):
        endpoint.extract_embedding(np.zeros((64, 10), dtype=np.float32))

    # gzip 压缩炸弹：压缩后很小，解压后超限同样截断
    def _send_gzip_bomb(handler: BaseHTTPRequestHandler) -> None:
        body = gzip.compress(json.dumps({"embedding": [0.1] * 200000}).encode())
        handler.send_response(200)
        handler.send_header("content-type", "application/json")
        handler.send_header("content-encoding", "gzip")
        handler.send_header("content-length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    routes["/embed"] = _send_gzip_bomb
    with pytest.raises(ModelLoadError):
        endpoint.extract_embedding(np.zeros((64, 10), dtype=np.float32))

    llm = OpenAICompatibleReviewLLMClient(
        base_url=f"{base}/v1", api_key="", model="m", timeout_seconds=5.0, max_response_bytes=10_000
    )
    _note, mode = llm.generate_review_note_with_source(
        driver_id="D1",
        cosine_similarity=0.5,
        natural_speech_prob=0.9,
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    assert mode == "mock_fallback"


def test_76_llm_content_parts_extracted_not_repr(http_server) -> None:
    base, routes = http_server
    routes["/v1/chat/completions"] = lambda h: _send_json(
        h,
        {
            "choices": [
                {
                    "message": {
                        "content": [
                            {"type": "text", "text": "灰区复核："},
                            {"type": "text", "text": "补采单人语音。"},
                        ]
                    }
                }
            ]
        },
    )
    llm = OpenAICompatibleReviewLLMClient(base_url=f"{base}/v1", api_key="", model="m")
    note, mode = llm.generate_review_note_with_source(
        driver_id="D1",
        cosine_similarity=0.5,
        natural_speech_prob=0.9,
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    assert mode == "openai_compatible"
    assert note == "灰区复核：补采单人语音。"

    routes["/v1/chat/completions"] = lambda h: _send_json(
        h, {"choices": [{"message": {"content": {"unexpected": 1}}}]}
    )
    note, mode = llm.generate_review_note_with_source(
        driver_id="D1",
        cosine_similarity=0.5,
        natural_speech_prob=0.9,
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    assert mode == "mock_fallback"
    assert "unexpected" not in note


# ---------------------------------------------------------------- 62/66/67/68


def test_62_67_weight_sanity_and_wrapped_load_errors(tmp_path: Path) -> None:
    model = LightCAMPlusPlusEncoder()
    zero_state = {k: torch.zeros_like(v) for k, v in model.state_dict().items()}
    zero_path = tmp_path / "zero.pt"
    torch.save(zero_state, zero_path)
    with pytest.raises(ModelLoadError, match="全为零"):
        LocalCAMPlusPlusMockAdapter(zero_path)

    nan_state = {k: v.clone() for k, v in model.state_dict().items()}
    first_key = next(iter(nan_state))
    nan_state[first_key] = torch.full_like(nan_state[first_key], float("nan"))
    nan_path = tmp_path / "nan.pt"
    torch.save(nan_state, nan_path)
    with pytest.raises(ModelLoadError, match="NaN"):
        LocalCAMPlusPlusMockAdapter(nan_path)

    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"not a checkpoint")
    with pytest.raises(ModelLoadError, match="加载失败"):
        LocalCAMPlusPlusMockAdapter(corrupt)
    with pytest.raises(ModelLoadError, match="不存在"):
        LocalCAMPlusPlusMockAdapter(tmp_path / "missing.pt")

    # 流水线过滤模型权重同样启动期校验
    filter_zero = tmp_path / "filter_zero.pt"
    torch.save(
        {k: torch.zeros_like(v) for k, v in TinyAudioCNN().state_dict().items()}, filter_zero
    )
    with pytest.raises(ModelLoadError):
        DriverVoiceVerificationPipeline(
            settings=Settings(
                _env_file=None,
                store_db_path=tmp_path / "s.sqlite3",
                filter_checkpoint_path=filter_zero,
            ),
            vad_adapter=OfflineAcousticVAD(),
            campp_adapter=_StubCAMPP(_basis()),
            review_llm=MockReviewLLMClient(),
            use_calibrated_thresholds=False,
        )


def test_66_external_data_in_encoder_id_hash(tmp_path: Path) -> None:
    model = tmp_path / "campp.onnx"
    def _field(no, payload):
        return bytes([(no << 3) | 2, len(payload)]) + payload
    entry = _field(1, b"location") + _field(2, b"campp.onnx.data")
    tensor = _field(13, entry)
    graph = _field(5, tensor)
    model.write_bytes(_field(7, graph))
    data = tmp_path / "campp.onnx.data"
    data.write_bytes(b"weights-v1")
    first = _model_id(model)
    data.write_bytes(b"weights-v2-different")
    assert _model_id(model) != first


def test_68_single_embedding_shape_validation() -> None:
    adapter = LocalCAMPlusPlusMockAdapter(checkpoint_path=None)
    with pytest.raises(ValueError, match="形状"):
        adapter.extract_embedding(np.ones(64, dtype=np.float32))
    with pytest.raises(ValueError, match="形状"):
        adapter.extract_embedding(np.ones((32, 10), dtype=np.float32))
    bad = np.ones((64, 10), dtype=np.float32)
    bad[0, 0] = np.nan
    with pytest.raises(ModelLoadError, match="NaN"):
        adapter.extract_embedding(bad)


# ---------------------------------------------------------------- 69-72


def test_69_split_param_validation() -> None:
    with pytest.raises(ValueError, match="min_seconds"):
        verification_windows(
            [], [], samples=16000, sample_rate=SR, min_seconds=4.0, max_seconds=3.0
        )
    with pytest.raises(ValueError):
        verification_windows(
            [], [], samples=16000, sample_rate=SR, min_seconds=0.4, max_seconds=0.0
        )
    with pytest.raises(ValueError):
        list(_split(0, 7 * SR, 4 * SR, 3 * SR))
    with pytest.raises(ValueError):
        list(_split(0, 7 * SR, SR, 0))


def test_70_mel_filterbank_readonly_and_finite() -> None:
    fb = build_mel_filterbank()
    with pytest.raises(ValueError, match="read-only"):
        fb[0, 0] = 1.0
    assert build_mel_filterbank()[0, 0] == fb[0, 0]
    with pytest.raises(ValueError, match="有限"):
        build_mel_filterbank(fmax=float("nan"))
    with pytest.raises(ValueError, match="有限"):
        build_mel_filterbank(fmin=float("inf"))


def test_71_spec_augment_param_validation() -> None:
    spec = torch.zeros(1, 64, 20)
    with pytest.raises(ValueError, match="freq_mask_param"):
        spec_augment(spec, freq_mask_param=-1)
    with pytest.raises(ValueError, match="num_freq_masks"):
        spec_augment(spec, num_freq_masks=-1)
    with pytest.raises(ValueError, match="noise_std"):
        spec_augment(spec, noise_std=float("nan"))
    with pytest.raises(ValueError, match="time_mask_param"):
        spec_augment(spec, time_mask_param=-2)


def test_72_synth_role_and_snr_validation() -> None:
    with pytest.raises(ValueError, match="role"):
        build_speaker_profile("X", "nav-tts", seed=1)
    profile = build_speaker_profile("X", "driver", seed=1)
    with pytest.raises(ValueError, match="snr_db"):
        synthesize_segment_waveform(profile, segment_seed=1, snr_db=float("nan"))
    bad_profile = SpeakerAcousticProfile(
        speaker_id="X",
        role="passanger",
        f0_hz=120.0,
        formants_hz=(500.0, 1500.0, 2500.0, 3500.0),
        bandwidths_hz=(100.0, 100.0, 100.0, 100.0),
        spectral_tilt=1.0,
        syllable_rate_hz=4.0,
        pitch_variation=0.05,
    )
    with pytest.raises(ValueError, match="role"):
        synthesize_segment_waveform(bad_profile, segment_seed=1)


# ---------------------------------------------------------------- 73/74/77


def test_73_save_checkpoint_atomic_and_int_buffer_dtype(tmp_path: Path, monkeypatch) -> None:
    model = TinyAudioCNN()
    path = tmp_path / "ckpt.pt"
    save_fp32_checkpoint(model, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    int_buffers = [k for k in state if k.endswith("num_batches_tracked")]
    assert int_buffers
    assert all(state[k].dtype == torch.int64 for k in int_buffers)
    assert all(v.dtype == torch.float32 for k, v in state.items() if k not in int_buffers)

    original = path.read_bytes()

    def _boom(*args, **kwargs):
        raise RuntimeError("模拟保存中途崩溃")

    monkeypatch.setattr(torch, "save", _boom)
    with pytest.raises(RuntimeError):
        save_fp32_checkpoint(model, path)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))


def test_74_mode_switch_thread_safe() -> None:
    model = TinyAudioCNN()
    mel = torch.zeros(1, 1, 64, 20)
    errors: list[BaseException] = []

    def predict_loop() -> None:
        try:
            for _ in range(10):
                prob = model.predict_natural_speech_prob(mel)
                assert torch.isfinite(prob).all()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    def toggle_loop() -> None:
        try:
            for _ in range(20):
                model.train()
                model.eval()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=predict_loop) for _ in range(3)] + [
        threading.Thread(target=toggle_loop)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors

    encoder = LightCAMPlusPlusEncoder()
    encoder.train()
    feats = torch.randn(1, 64, 10)

    def encode_loop() -> None:
        try:
            for _ in range(10):
                out = encoder(feats)
                assert torch.isfinite(out).all()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=encode_loop) for _ in range(3)] + [
        threading.Thread(target=lambda: [encoder.eval() or encoder.train() for _ in range(20)])
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert not errors


def test_77_decoder_param_validation_consistent(tmp_path: Path) -> None:
    wav_path = tmp_path / "a.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(((_sine(0.5)) * 32767).astype("<i2").tobytes())
    raw = wav_path.read_bytes()
    with pytest.raises(AudioValidationError, match="后端"):
        decode_audio_bytes(raw, filename="a.wav", backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(AudioValidationError, match="后端"):
        decode_audio_with_metadata(wav_path, backend="bogus")  # type: ignore[arg-type]
    with pytest.raises(AudioValidationError, match="max_file_mb"):
        decode_audio_bytes(raw, filename="a.wav", max_file_mb=float("nan"))
    with pytest.raises(AudioValidationError, match="max_file_mb"):
        decode_audio_with_metadata(wav_path, max_file_mb=float("nan"))
    with pytest.raises(AudioValidationError, match="timeout_seconds"):
        decode_audio_bytes(raw, filename="a.wav", timeout_seconds=float("inf"))
    with pytest.raises(AudioValidationError, match="max_duration_seconds"):
        decode_audio_with_metadata(wav_path, max_duration_seconds=-1)
