"""预训练 CAM++、本地轻量模型与 HTTP 声纹服务共用的 192 维编码接口。"""

from __future__ import annotations

import codecs
import hashlib
import io
import json
import logging
import math
import threading
import time
import uuid
import zlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import torch

from driver_voice_verify.audio.campp_features import extract_campp_fbank
from driver_voice_verify.audio.features import extract_log_mel, validate_waveform_array
from driver_voice_verify.config import Settings, secret_value
from driver_voice_verify.exceptions import ModelLoadError
from driver_voice_verify.models.speaker_encoder import LightCAMPlusPlusEncoder

logger = logging.getLogger("driver_voice_verify.adapters.camplusplus")


class ResponseTooLargeError(ValueError):
    """响应体超过大小上限。"""


class TotalDeadlineExceededError(TimeoutError):
    """请求总耗时超过配置的截止时间。"""


def validate_timeout_seconds(timeout_seconds: float) -> float:
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError(f"timeout_seconds 必须为正有限值，收到 {timeout_seconds!r}。")
    value = float(timeout_seconds)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"timeout_seconds 必须为正有限值，收到 {timeout_seconds!r}。")
    return value


def validate_max_response_bytes(max_response_bytes: int) -> int:
    if isinstance(max_response_bytes, bool) or not isinstance(max_response_bytes, int):
        raise ValueError(f"max_response_bytes 必须为正整数，收到 {max_response_bytes!r}。")
    if max_response_bytes <= 0:
        raise ValueError(f"max_response_bytes 必须为正整数，收到 {max_response_bytes!r}。")
    return max_response_bytes


def _decompressors_for(content_encoding: str | None) -> list[zlib.decompressobj]:
    """按应用顺序的逆序返回解压器链，支持 gzip, deflate 等多值编码。"""
    encodings = [
        e.strip().lower() for e in (content_encoding or "identity").split(",") if e.strip()
    ]
    chain: list[zlib.decompressobj] = []
    for encoding in reversed(encodings):
        if encoding in {"identity", ""}:
            continue
        if encoding in {"gzip", "x-gzip"}:
            chain.append(zlib.decompressobj(31))
        elif encoding == "deflate":
            chain.append(zlib.decompressobj(zlib.MAX_WBITS))
        elif encoding == "br":
            raise ValueError("不支持的响应 Content-Encoding: 'br'（未声明接受该编码）。")
        else:
            raise ValueError(f"不支持的响应 Content-Encoding: {encoding!r}。")
    return chain


def _decompressor_for(content_encoding: str | None) -> zlib.decompressobj | None:
    chain = _decompressors_for(content_encoding)
    return chain[0] if chain else None


def _post_json_limited_inner(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout: float,
    limit: int,
    deadline: float,
) -> Any:
    httpx_timeout = httpx.Timeout(connect=timeout, read=timeout, write=timeout, pool=timeout)
    request_headers = {**headers, "Accept-Encoding": "gzip, deflate"}
    body = bytearray()
    # trust_env=False：密钥与声纹特征绝不经环境代理转发。
    with (
        httpx.Client(timeout=httpx_timeout, trust_env=False) as client,
        client.stream("POST", url, headers=request_headers, json=payload) as resp,
    ):
        resp.raise_for_status()
        if time.monotonic() > deadline:
            raise TotalDeadlineExceededError(
                f"请求总耗时超过截止时间 {timeout:.3f}s，已中止慢滴响应。"
            )
        declared = resp.headers.get("content-length")
        if declared is not None and resp.headers.get("content-encoding") is None:
            try:
                declared_len = int(declared)
            except ValueError:
                declared_len = -1
            if declared_len > limit:
                raise ResponseTooLargeError(
                    f"响应体声明大小 {declared_len} 字节超过上限 {limit} 字节。"
                )
        charset = "utf-8"
        content_type = resp.headers.get("content-type", "")
        for part in content_type.split(";")[1:]:
            if part.strip().lower().startswith("charset="):
                charset = part.strip().split("=", 1)[1].strip().strip('"') or "utf-8"
        try:
            codecs.lookup(charset)
        except LookupError as exc:
            raise ValueError(f"不支持的响应 charset: {charset!r}。") from exc
        chain = _decompressors_for(resp.headers.get("content-encoding"))

        def _feed(piece: bytes) -> None:
            data = piece
            for index, decompressor in enumerate(chain):
                room = limit + 1 - len(body) if index == len(chain) - 1 else 0
                try:
                    data = decompressor.decompress(data, room)
                except zlib.error:
                    # deflate 存在 raw/zlib 包装歧义：首块失败时换 raw 重试一次。
                    if index == 0 and not body:
                        raw = zlib.decompressobj(-zlib.MAX_WBITS)
                        chain[0] = raw
                        data = raw.decompress(piece, room)
                    else:
                        raise
                if decompressor.unconsumed_tail:
                    raise ResponseTooLargeError(
                        f"响应体解压后超过大小上限 {limit} 字节，已中止读取。"
                    )
            body.extend(data)
            if len(body) > limit:
                raise ResponseTooLargeError(f"响应体超过大小上限 {limit} 字节，已中止读取。")

        for chunk in resp.iter_raw():
            if time.monotonic() > deadline:
                raise TotalDeadlineExceededError(
                    f"请求总耗时超过截止时间 {timeout:.3f}s，已中止慢滴响应。"
                )
            if chunk:
                _feed(chunk)
        for decompressor in chain:
            tail = decompressor.flush(limit + 1 - len(body))
            body.extend(tail)
            if len(body) > limit:
                raise ResponseTooLargeError(f"响应体超过大小上限 {limit} 字节，已中止读取。")
            if not decompressor.eof or decompressor.unused_data:
                raise ValueError("响应压缩流不完整或含尾随垃圾，拒绝接受。")
    if time.monotonic() > deadline:
        raise TotalDeadlineExceededError(f"请求总耗时超过截止时间 {timeout:.3f}s，已中止慢滴响应。")

    def _reject_constant(value: str) -> Any:
        raise ValueError(f"响应 JSON 含非标准常量 {value}。")

    return json.loads(
        bytes(body).decode(charset), parse_constant=_reject_constant
    )


def post_json_limited(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    max_response_bytes: int,
) -> Any:
    """POST JSON 并在总截止时间内流式读取、限大小解析响应体。

    httpx 超时是逐阶段的，无数据阻塞时截止检查无法触发；故请求在守护线程
    执行，主线程以总预算 join，超时即放弃等待并释放并发槽（线程由 httpx
    阶段超时最终回收）。
    """
    timeout = validate_timeout_seconds(timeout_seconds)
    limit = validate_max_response_bytes(max_response_bytes)
    deadline = time.monotonic() + timeout
    outcome: dict[str, Any] = {}

    def _run() -> None:
        try:
            outcome["value"] = _post_json_limited_inner(
                url, headers=headers, payload=payload,
                timeout=timeout, limit=limit, deadline=deadline,
            )
        except BaseException as exc:  # noqa: BLE001 - 原样回传给调用线程
            outcome["error"] = exc

    worker = threading.Thread(target=_run, daemon=True, name="post-json-limited")
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise TotalDeadlineExceededError(
            f"请求总耗时超过截止时间 {timeout:.3f}s，已中止慢滴响应。"
        )
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


# 与播报过滤器 Log-Mel 的中心窗口一致：长片段声纹证据统一取中心 3 秒，
# 避免过滤器看中心 3 秒、ONNX 看整段、时间戳却报整段的口径不一致。
EVIDENCE_WINDOW_SAMPLES = 48000
DEFAULT_MAX_RESPONSE_BYTES = 1_000_000


def _file_digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(data) and shift < 70:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
    raise ValueError("protobuf varint 损坏")


def _iter_fields(data: bytes):
    pos = 0
    while pos < len(data):
        key, pos = _read_varint(data, pos)
        field_no, wire = key >> 3, key & 7
        if wire == 0:
            value, pos = _read_varint(data, pos)
            yield field_no, wire, value
        elif wire == 2:
            length, pos = _read_varint(data, pos)
            if pos + length > len(data):
                raise ValueError("protobuf 长度越界")
            yield field_no, wire, data[pos : pos + length]
            pos += length
        elif wire == 5:
            yield field_no, wire, data[pos : pos + 4]
            pos += 4
        elif wire == 1:
            yield field_no, wire, data[pos : pos + 8]
            pos += 8
        else:
            raise ValueError("protobuf wire type 不支持")


def _tensor_external_locations(tensor: bytes) -> list[str]:
    locations: list[str] = []
    for field_no, wire, value in _iter_fields(tensor):
        if field_no == 13 and wire == 2:  # TensorProto.external_data
            entry: dict[str, str] = {}
            for k_no, k_wire, k_val in _iter_fields(value):
                if k_wire == 2 and k_no in (1, 2):
                    entry["key" if k_no == 1 else "value"] = k_val.decode("utf-8", "replace")
            if entry.get("key") == "location" and entry.get("value"):
                locations.append(entry["value"])
    return locations


def _onnx_external_locations(graph_bytes: bytes) -> list[str]:
    """结构化解析 ModelProto.graph.initializer/node.attribute 的 external_data location。"""
    locations: list[str] = []
    for field_no, wire, graph in _iter_fields(graph_bytes):
        if field_no != 7 or wire != 2:
            continue
        for g_no, g_wire, g_val in _iter_fields(graph):
            if g_wire != 2:
                continue
            if g_no in (5, 15):  # initializer / sparse_initializer
                locations.extend(_tensor_external_locations(g_val))
            elif g_no == 1:  # node -> attribute(5) -> t(5)/tensors(6)
                for n_no, n_wire, n_val in _iter_fields(g_val):
                    if n_no != 5 or n_wire != 2:
                        continue
                    for a_no, a_wire, a_val in _iter_fields(n_val):
                        if a_wire == 2 and a_no in (5, 6):
                            locations.extend(_tensor_external_locations(a_val))
    return locations


def _external_data_files(path: Path) -> list[Path]:
    """按 ONNX 图中 external_data location 精确收集权重文件（含子目录）。

    不再按文件名子串猜测：无关 .data 不进哈希，被引用的子目录权重必进哈希。
    """
    try:
        graph_bytes = path.read_bytes()
        locations = _onnx_external_locations(graph_bytes)
    except (OSError, ValueError):
        return []
    found: dict[str, Path] = {}
    base = path.parent.resolve()
    for location in locations:
        rel = Path(location)
        if rel.is_absolute():
            continue
        candidate = (base / rel).resolve()
        if not candidate.is_relative_to(base) or not candidate.is_file():
            continue
        found[candidate.relative_to(base).as_posix()] = candidate
    return [found[name] for name in sorted(found)]


def _model_id(path: Path) -> str:
    """模型权重变化时阻止沿用上一个编码器的模板和校准阈值。

    哈希纳入 external data 权重文件；无 external data 时与旧版纯文件哈希一致。
    """
    digest = hashlib.sha256()
    digest.update(_file_digest(path))
    external = _external_data_files(path)
    for ext_path in external:
        digest.update(ext_path.relative_to(path.parent.resolve()).as_posix().encode())
        digest.update(_file_digest(ext_path))
    if not external:
        return _file_digest(path).hex()[:16]
    return digest.hexdigest()[:16]


def _unit_vector(raw: object) -> np.ndarray:
    arr_raw = np.asarray(raw)
    if arr_raw.dtype.kind not in "fiu":
        raise ModelLoadError(f"声纹编码器输出类型无效，收到 dtype={arr_raw.dtype}。")
    arr = arr_raw.astype(np.float64)
    if arr.shape == (1, 192):
        vec = arr[0]
    elif arr.shape == (192,):
        vec = arr
    else:
        raise ModelLoadError(
            f"声纹编码器输出形状无效，预期 (192,) 或 (1, 192)，实际为 {arr.shape}。"
        )
    if not np.isfinite(vec).all():
        raise ModelLoadError("声纹编码器输出包含 NaN 或 Inf 非有限值。")
    scale = float(np.max(np.abs(vec))) if vec.size else 0.0
    if scale == 0.0 or not math.isfinite(scale):
        raise ModelLoadError("声纹编码器必须输出有效的 192 维非零向量。")
    scaled = vec / scale
    norm = float(np.linalg.norm(scaled))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ModelLoadError("声纹编码器必须输出有效的 192 维非零向量。")
    return (scaled / norm).astype(np.float32)


def _validate_log_mel(log_mel: object, *, expected_rows: int) -> np.ndarray:
    """单条/批量共用的频谱输入校验，形状/类型/有限性不对称会让裸异常冒泡。"""
    raw = np.asarray(log_mel)
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"Log-Mel 输入必须为实数数值数组，收到 dtype={raw.dtype}。")
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != expected_rows or arr.shape[1] < 1:
        raise ValueError(f"Log-Mel 输入形状必须为 ({expected_rows}, T>=1)，实际为 {arr.shape}。")
    if not np.isfinite(arr).all():
        raise ModelLoadError("声纹输入包含 NaN 或 Inf 非有限值。")
    return arr


def _validate_state_dict_sanity(state: object, *, source_name: str) -> dict:
    """加载期权重健全性检查：NaN/全零权重在启动期报错，不拖到每个请求。"""
    if not isinstance(state, dict) or not state:
        raise ModelLoadError(f"权重文件 {source_name} 内容无效：预期非空 state_dict。")
    floating_total = 0
    floating_nonzero = 0
    for key, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise ModelLoadError(f"权重文件 {source_name} 中 {key} 不是 Tensor。")
        if value.is_floating_point() or value.is_complex():
            floating_total += value.numel()
            if not torch.isfinite(value).all():
                raise ModelLoadError(f"权重文件 {source_name} 中 {key} 包含 NaN/Inf。")
            if value.numel() and float(value.abs().max()) > 1e4:
                raise ModelLoadError(f"权重文件 {source_name} 中 {key} 幅值异常过大，疑似损坏。")
            if key.endswith("running_var") and bool((value < 0).any()):
                raise ModelLoadError(f"权重文件 {source_name} 中 {key} 含负方差，疑似损坏。")
            floating_nonzero += int(torch.count_nonzero(value).item())
    if floating_total == 0 or floating_nonzero == 0:
        raise ModelLoadError(f"权重文件 {source_name} 浮点权重全为零，疑似损坏或未训练占位文件。")
    if floating_nonzero < max(1, floating_total // 100):
        raise ModelLoadError(f"权重文件 {source_name} 非零权重占比过低，疑似损坏。")
    return state


def is_fallback_mode(mode: str) -> bool:
    return mode.endswith("_fallback")


def _checked_log_mel(
    wav: np.ndarray, log_mel: np.ndarray | None, *, sample_rate: int
) -> np.ndarray:
    """log_mel 必须与 waveform 对应：重算比对，杜绝 A 音频配 B 频谱。"""
    expected = extract_log_mel(wav, sample_rate=sample_rate)
    if log_mel is None:
        return expected
    provided = np.asarray(log_mel)
    if provided.dtype.kind not in "fiu" or provided.ndim != 2 or not np.isfinite(provided).all():
        raise ValueError("log_mel 必须为二维有限实数数组。")
    if provided.shape == expected.shape and not np.allclose(
        provided.astype(np.float64), expected.astype(np.float64), rtol=1e-3, atol=1e-3
    ):
        raise ValueError("log_mel 与 waveform 不对应，拒绝用错位频谱提取声纹。")
    return provided.astype(np.float32)


class CAMPlusPlusAdapter(ABC):
    """192 维 L2 归一化声纹向量提取统一接口。"""

    mode: str = "local_mock"
    embedding_dim: int = 192

    requires_waveform = False
    encoder_id = "custom"

    @property
    def primary_encoder_id(self) -> str:
        """主编码器坐标系 ID。模板按此 ID 注册/查找，fallback 不得冒充。"""
        return self.encoder_id

    @property
    def primary_mode(self) -> str:
        return self.mode

    def extract_waveform(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
        log_mel: np.ndarray | None = None,
    ) -> np.ndarray:
        """本地模型可复用播报过滤频谱。预训练模型需从原始 PCM 另提特征。"""
        wav = validate_waveform_array(waveform, sample_rate=sample_rate)
        mel = _checked_log_mel(wav, log_mel, sample_rate=sample_rate)
        return self.extract_embedding(mel)

    def extract_waveform_with_meta(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
        log_mel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, str, str]:
        """返回 (192 维单位向量, 本次实际 mode, 本次实际 encoder_id)，避免并发共享状态串扰。"""
        vec = self.extract_waveform(waveform, sample_rate=sample_rate, log_mel=log_mel)
        return vec, self.mode, self.encoder_id

    def extract_embedding_with_meta(
        self, log_mel: np.ndarray
    ) -> tuple[np.ndarray, str, str]:
        vec = self.extract_embedding(log_mel)
        return vec, self.mode, self.encoder_id

    @abstractmethod
    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        """输入单条片段 Log-Mel 频谱 (F, T)，返回形状为 (192,) 的 L2 归一化 float32 向量。"""

    def extract_batch(self, log_mel_batch: np.ndarray) -> np.ndarray:
        """批量提取声纹向量，输入 (N, F, T)，返回 (N, 192)。"""
        raw = np.asarray(log_mel_batch)
        if raw.dtype.kind not in "fiu":
            raise ValueError(f"批量频谱输入必须为实数数值数组，收到 dtype={raw.dtype}。")
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"批量频谱输入必须为三维 (N, F, T)，实际为 {arr.shape}。")
        if len(arr) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ModelLoadError("批量声纹输入包含 NaN 或 Inf 非有限值。")
        return np.stack([self.extract_embedding(m) for m in arr], axis=0)


class LocalCAMPlusPlusMockAdapter(CAMPlusPlusAdapter):
    """离线本地 192 维 CAM++ 风格声纹编码器（未加载预训练官方 CAM++ 权重时使用）。"""

    def __init__(self, checkpoint_path: Path | None = None, *, n_mels: int = 64) -> None:
        self.mode = "local_mock"
        self.embedding_dim = 192
        self._n_mels = n_mels
        self._model = LightCAMPlusPlusEncoder(n_mels=n_mels, embedding_dim=192)
        # 未加载权重时为每个实例生成唯一 encoder_id（保留 :untrained 后缀），防止跨进程随机权重混用模板
        self.encoder_id = f"local_mock:{uuid.uuid4().hex[:12]}:untrained"
        self._loaded_checkpoint = False
        if checkpoint_path is not None:
            ckpt = Path(checkpoint_path)
            if not ckpt.is_file():
                raise ModelLoadError(f"本地声纹权重文件不存在: {ckpt.name}。")
            # 先算哈希再加载：哈希对应实际被加载的那份字节，文件在加载后被换
            # 不会让 encoder_id 指向另一份权重。加载错误统一包装为 ModelLoadError。
            raw_bytes = ckpt.read_bytes()
            model_id = hashlib.sha256(raw_bytes).hexdigest()[:16]
            try:
                state = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=True)
            except Exception as exc:
                raise ModelLoadError(f"本地声纹权重加载失败，请检查 {ckpt.name}。") from exc
            _validate_state_dict_sanity(state, source_name=ckpt.name)
            try:
                self._model.load_state_dict(state)
            except Exception as exc:
                raise ModelLoadError(f"本地声纹权重与模型结构不匹配，请检查 {ckpt.name}。") from exc
            self._loaded_checkpoint = True
            self.encoder_id = f"local_mock:{model_id}"
        self._model.eval()

    @property
    def has_trained_weights(self) -> bool:
        return self._loaded_checkpoint

    @torch.no_grad()
    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        mel = _validate_log_mel(log_mel, expected_rows=self._n_mels)
        tensor = torch.from_numpy(np.ascontiguousarray(mel)).unsqueeze(0).unsqueeze(0)
        try:
            emb = self._model(tensor)[0].cpu().numpy().astype(np.float32)
        except Exception as exc:
            raise ModelLoadError("本地声纹编码器推理失败。") from exc
        return _unit_vector(emb)

    @torch.no_grad()
    def extract_batch(self, log_mel_batch: np.ndarray) -> np.ndarray:
        raw = np.asarray(log_mel_batch)
        if raw.dtype.kind not in "fiu":
            raise ValueError(f"批量频谱输入必须为实数数值数组，收到 dtype={raw.dtype}。")
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] != self._n_mels or arr.shape[2] < 1:
            raise ValueError(
                f"批量频谱输入必须为三维 (N, {self._n_mels}, T>=1)，实际为 {arr.shape}。"
            )
        if len(arr) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ModelLoadError("批量声纹输入包含 NaN 或 Inf 非有限值。")
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(1)
        try:
            out = self._model(tensor).cpu().numpy().astype(np.float32)
        except Exception as exc:
            raise ModelLoadError("本地声纹编码器批量推理失败。") from exc
        if out.shape != (len(arr), self.embedding_dim) or not np.isfinite(out).all():
            raise ModelLoadError("批量声纹编码器输出形状无效或包含非有限值。")
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms < 1e-8):
            raise ModelLoadError("批量声纹编码器输出包含零向量或无效范数。")
        return out / norms


class OnnxCAMPlusPlusAdapter(CAMPlusPlusAdapter):
    """预训练 3D-Speaker CAM++。只在显式提供备用模型时允许初始化降级。"""

    def __init__(
        self, onnx_path: Path, fallback: LocalCAMPlusPlusMockAdapter | None = None,
        *, intra_threads: int = 1,
    ) -> None:
        self._fallback = fallback
        self._session = None
        self.initialized_via_fallback = False
        self._primary_mode = "campp_onnx"
        self._primary_encoder_id: str | None = None
        try:
            import onnxruntime as ort

            if not onnx_path.is_file():
                raise FileNotFoundError(onnx_path)
            # 先哈希（含 external data）再建 session，ID 对应实际加载的权重字节。
            model_id = _model_id(onnx_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = intra_threads
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            (inp,) = session.get_inputs()
            if inp.type != "tensor(float)" or len(inp.shape) != 3 or inp.shape[-1] != 80:
                raise ValueError("预期 CAM++ 输入为 tensor(float) [batch, frames, 80]。")
            outputs = session.get_outputs()
            if len(outputs) != 1:
                raise ValueError("CAM++ ONNX 须恰有一个输出。")
            out_shape = outputs[0].shape
            if len(out_shape) not in (1, 2) or out_shape[-1] != 192:
                raise ValueError("预期 CAM++ 输出形状为 [batch, 192] 或 [192]。")
            meta = session.get_modelmeta().custom_metadata_map
            if str(meta.get("sample_rate", "16000")).strip() != "16000":
                raise ValueError("预期 16 kHz CAM++ 权重。")
            _norm_raw = str(meta.get("normalize_samples", "1")).strip().lower()
            if _norm_raw in {"1", "true", "yes"}:
                self._normalize_samples = True
            elif _norm_raw in {"0", "false", "no"}:
                self._normalize_samples = False
            else:
                raise ValueError(f"CAM++ metadata normalize_samples 非法: {_norm_raw!r}。")
            self._input_name = inp.name
            # 加载期探活：NaN/全零权重或异形图在启动期暴露，不拖到每个请求。
            probe = session.run(None, {self._input_name: np.zeros((1, 100, 80), dtype=np.float32)})[
                0
            ]
            _unit_vector(probe)
            if _model_id(onnx_path) != model_id:
                raise ValueError("CAM++ 权重在加载期间被替换，encoder_id 与实际字节不一致。")
            self._primary_encoder_id = f"campp_onnx:{model_id}"
            self.encoder_id = self._primary_encoder_id
            self.requires_waveform = True
            self.mode = "campp_onnx"
            self._session = session
        except Exception as exc:
            if fallback is None:
                raise ModelLoadError(f"CAM++ ONNX 权重加载失败，请检查 {onnx_path.name}。") from exc
            logger.warning("未加载 CAM++，启用显式配置的本地备用模型。")
            # 显式配置的备用初始化即以本地模型为正式坐标系运行（可注册/可自动判定），
            # 不再是永远无法注册的死路；来源以 initialized_via_fallback 标记。
            self.initialized_via_fallback = True
            self.mode = "local_mock"
            self.encoder_id = fallback.encoder_id
            self._primary_encoder_id = fallback.encoder_id
            self._primary_mode = "local_mock"

    @property
    def primary_encoder_id(self) -> str:
        return self._primary_encoder_id or self.encoder_id

    @property
    def primary_mode(self) -> str:
        return self._primary_mode

    def extract_waveform(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
        log_mel: np.ndarray | None = None,
    ) -> np.ndarray:
        wav = validate_waveform_array(waveform, sample_rate=sample_rate)
        if self._session is None:
            return super().extract_waveform(wav, sample_rate=sample_rate, log_mel=log_mel)
        # 与过滤器/本地模型统一证据窗口：长片段取中心 3 秒。
        if len(wav) > EVIDENCE_WINDOW_SAMPLES:
            start = (len(wav) - EVIDENCE_WINDOW_SAMPLES) // 2
            wav = wav[start : start + EVIDENCE_WINDOW_SAMPLES]
        fbank = extract_campp_fbank(
            wav, sample_rate=sample_rate, normalize_samples=self._normalize_samples
        )
        return self.extract_embedding(fbank)

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        if self._session is None:
            assert self._fallback is not None
            return self._fallback.extract_embedding(log_mel)
        mel = _validate_log_mel(log_mel, expected_rows=80)
        feat = np.ascontiguousarray(mel.T[None], dtype=np.float32)
        try:
            output = self._session.run(None, {self._input_name: feat})[0]
        except Exception as exc:
            # 不在单次推理失败后切换编码器。两个模型向量维度相同，坐标系仍然不同。
            raise ModelLoadError("CAM++ 推理失败。") from exc
        return _unit_vector(output)


class EndpointCAMPlusPlusAdapter(CAMPlusPlusAdapter):
    """兼容现有 HTTP 服务约定，服务侧接收 64 维 Log-Mel。

    回退到本地备用模型时不永久覆盖主模式/编码器配置，且严禁在同一实例内将已确立的远程坐标系
    静默切换到本地坐标系进行跨空间点积。注册模板按 primary_encoder_id 归属，
    fallback 期间的注册由流水线拒绝，避免恢复后模板成孤儿。
    """

    def __init__(
        self,
        *,
        endpoint_url: str,
        api_key: str = "",
        fallback: LocalCAMPlusPlusMockAdapter | None = None,
        timeout_seconds: float = 10.0,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> None:
        if not isinstance(endpoint_url, str) or not endpoint_url.strip():
            raise ModelLoadError("endpoint 模式需要非空 CAMPP_ENDPOINT_URL。")
        self._url = endpoint_url.rstrip("/")
        self._api_key = api_key
        self._fallback = fallback
        self._timeout = validate_timeout_seconds(timeout_seconds)
        self._max_response_bytes = validate_max_response_bytes(max_response_bytes)
        self._primary_mode = "campp_endpoint"
        self._primary_encoder_id = (
            "campp_endpoint:" + hashlib.sha256(self._url.encode()).hexdigest()[:16]
        )
        self._last_mode = self._primary_mode
        self._last_encoder_id = self._primary_encoder_id
        self._locked_primary = False
        self._state_lock = threading.Lock()

    @property
    def mode(self) -> str:
        return self._last_mode

    @property
    def encoder_id(self) -> str:
        return self._last_encoder_id

    @property
    def primary_encoder_id(self) -> str:
        return self._primary_encoder_id

    @property
    def primary_mode(self) -> str:
        return self._primary_mode

    def extract_embedding_with_meta(self, log_mel: np.ndarray) -> tuple[np.ndarray, str, str]:
        mel = _validate_log_mel(log_mel, expected_rows=64)
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            body = post_json_limited(
                self._url,
                headers=headers,
                payload={"log_mel": mel.tolist()},
                timeout_seconds=self._timeout,
                max_response_bytes=self._max_response_bytes,
            )
            if not isinstance(body, dict) or "embedding" not in body:
                raise ModelLoadError("远程声纹服务响应缺少 embedding 字段。")
            vec = _unit_vector(body["embedding"])
            with self._state_lock:
                self._locked_primary = True
                self._last_mode = self._primary_mode
                self._last_encoder_id = self._primary_encoder_id
            return vec, self._primary_mode, self._primary_encoder_id
        except Exception as exc:
            if self._fallback is None:
                raise ModelLoadError("远程声纹推理失败。") from exc
            with self._state_lock:
                locked = self._locked_primary
            if locked:
                raise ModelLoadError(
                    "远程声纹服务异常，禁止在同一实例中切换至不同向量空间的本地备用编码器。"
                ) from exc
            vec = self._fallback.extract_embedding(mel)
            with self._state_lock:
                if self._locked_primary:
                    raise ModelLoadError(
                        "远程声纹服务异常，禁止在同一实例中切换至不同向量空间的本地备用编码器。"
                    ) from exc
                self._last_mode = "local_mock_fallback"
                self._last_encoder_id = self._fallback.encoder_id
            return vec, "local_mock_fallback", self._fallback.encoder_id

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        vec, _, _ = self.extract_embedding_with_meta(log_mel)
        return vec

    def extract_waveform_with_meta(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
        log_mel: np.ndarray | None = None,
    ) -> tuple[np.ndarray, str, str]:
        wav = validate_waveform_array(waveform, sample_rate=sample_rate)
        mel = _checked_log_mel(wav, log_mel, sample_rate=sample_rate)
        return self.extract_embedding_with_meta(mel)


def create_campp_adapter(settings: Settings) -> CAMPlusPlusAdapter:
    """auto 仅在未配置外部模型时选择本地编码器。指定模型后，失败即报告错误。"""
    mode = settings.campp_mode
    if mode == "onnx" or (mode == "auto" and settings.campp_onnx_path.strip()):
        return OnnxCAMPlusPlusAdapter(
            Path(settings.campp_onnx_path), intra_threads=settings.campp_threads
        )
    if mode == "endpoint" or (mode == "auto" and settings.campp_endpoint_url.strip()):
        if not settings.campp_endpoint_url.strip():
            raise ModelLoadError("endpoint 模式需要 CAMPP_ENDPOINT_URL。")
        return EndpointCAMPlusPlusAdapter(
            endpoint_url=settings.campp_endpoint_url,
            api_key=secret_value(settings.campp_api_key),
            timeout_seconds=float(getattr(settings, "campp_timeout_seconds", 10.0)),
            max_response_bytes=int(
                getattr(settings, "campp_max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES)
            ),
        )
    if not settings.campp_local_checkpoint_path.is_file():
        raise ModelLoadError("本地声纹权重缺失，请先训练本地编码器或配置预训练模型。")
    return LocalCAMPlusPlusMockAdapter(settings.campp_local_checkpoint_path, n_mels=settings.n_mels)
