"""预训练 CAM++、本地轻量模型与 HTTP 声纹服务共用的 192 维编码接口。"""

from __future__ import annotations

import hashlib
import json
import logging
import math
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


def _decompressor_for(content_encoding: str | None) -> zlib.decompressobj | None:
    encoding = (content_encoding or "identity").strip().lower()
    if encoding in {"", "identity"}:
        return None
    if encoding in {"gzip", "x-gzip"}:
        return zlib.decompressobj(31)
    if encoding == "deflate":
        return zlib.decompressobj(zlib.MAX_WBITS)
    raise ValueError(f"不支持的响应 Content-Encoding: {content_encoding!r}。")


def post_json_limited(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
    max_response_bytes: int,
) -> Any:
    """POST JSON 并在总截止时间内流式读取、限大小解析响应体。

    httpx timeout 是单次操作超时，慢滴响应可长期占线程；这里 timeout_seconds
    是整个请求总预算，每块到达后立即检查截止时间。必须用 iter_raw 而非
    iter_bytes（后者按 chunk_size 缓冲凑满才产出，截止检查被推迟），故手动
    增量解压 gzip/deflate 并按解压后大小限额，压缩炸弹同样被截断。
    """
    timeout = validate_timeout_seconds(timeout_seconds)
    limit = validate_max_response_bytes(max_response_bytes)
    deadline = time.monotonic() + timeout
    httpx_timeout = httpx.Timeout(connect=timeout, read=timeout, write=timeout, pool=timeout)
    request_headers = {**headers, "Accept-Encoding": "gzip, deflate"}
    body = bytearray()
    with (
        httpx.Client(timeout=httpx_timeout) as client,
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
        decompressor = _decompressor_for(resp.headers.get("content-encoding"))

        def _consume(piece: bytes) -> None:
            if decompressor is None:
                body.extend(piece)
            else:
                room = limit + 1 - len(body)
                body.extend(decompressor.decompress(piece, room))
                if decompressor.unconsumed_tail:
                    raise ResponseTooLargeError(
                        f"响应体解压后超过大小上限 {limit} 字节，已中止读取。"
                    )
            if len(body) > limit:
                raise ResponseTooLargeError(f"响应体超过大小上限 {limit} 字节，已中止读取。")

        for chunk in resp.iter_raw():
            if time.monotonic() > deadline:
                raise TotalDeadlineExceededError(
                    f"请求总耗时超过截止时间 {timeout:.3f}s，已中止慢滴响应。"
                )
            if chunk:
                _consume(chunk)
        if decompressor is not None:
            body.extend(decompressor.flush(limit + 1 - len(body)))
            if len(body) > limit:
                raise ResponseTooLargeError(f"响应体超过大小上限 {limit} 字节，已中止读取。")
    if time.monotonic() > deadline:
        raise TotalDeadlineExceededError(f"请求总耗时超过截止时间 {timeout:.3f}s，已中止慢滴响应。")
    return json.loads(bytes(body).decode("utf-8"))


# 与播报过滤器 Log-Mel 的中心窗口一致：长片段声纹证据统一取中心 3 秒，
# 避免过滤器看中心 3 秒、ONNX 看整段、时间戳却报整段的口径不一致。
EVIDENCE_WINDOW_SAMPLES = 48000
DEFAULT_MAX_RESPONSE_BYTES = 1_000_000


def _file_digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _external_data_files(path: Path) -> list[Path]:
    """找出 ONNX external data 权重文件（与 .onnx 同目录）。

    只哈希 .onnx 图时，替换 .onnx.data 会改变向量坐标系而 encoder_id 不变，
    旧模板/校准阈值被静默沿用。候选：<name>.data、<stem>.data，以及文件名
    出现在模型图字节中（external_data location 记录）的同目录 .data/.bin 文件。
    """
    candidates: dict[str, Path] = {}
    for candidate in (path.with_name(path.name + ".data"), path.with_suffix(".data")):
        if candidate.is_file():
            candidates[candidate.name] = candidate
    try:
        graph_bytes = path.read_bytes()
    except OSError:
        graph_bytes = b""
    if graph_bytes:
        for sibling in path.parent.iterdir():
            if (
                sibling.is_file()
                and sibling != path
                and sibling.suffix.lower() in {".data", ".bin"}
                and sibling.name.encode() in graph_bytes
            ):
                candidates[sibling.name] = sibling
    return [candidates[name] for name in sorted(candidates)]


def _model_id(path: Path) -> str:
    """模型权重变化时阻止沿用上一个编码器的模板和校准阈值。

    哈希纳入 external data 权重文件；无 external data 时与旧版纯文件哈希一致。
    """
    digest = hashlib.sha256()
    digest.update(_file_digest(path))
    external = _external_data_files(path)
    for ext_path in external:
        digest.update(ext_path.name.encode())
        digest.update(_file_digest(ext_path))
    if not external:
        return _file_digest(path).hex()[:16]
    return digest.hexdigest()[:16]


def _unit_vector(raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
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
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ModelLoadError("声纹编码器必须输出有效的 192 维非零向量。")
    return vec / norm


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
            floating_nonzero += int(torch.count_nonzero(value).item())
    if floating_total == 0 or floating_nonzero == 0:
        raise ModelLoadError(f"权重文件 {source_name} 浮点权重全为零，疑似损坏或未训练占位文件。")
    return state


def is_fallback_mode(mode: str) -> bool:
    return mode.endswith("_fallback")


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
        mel = log_mel if log_mel is not None else extract_log_mel(wav, sample_rate=sample_rate)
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
            model_id = _model_id(ckpt)
            try:
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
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
        self, onnx_path: Path, fallback: LocalCAMPlusPlusMockAdapter | None = None
    ) -> None:
        self._fallback = fallback
        self._session = None
        self._primary_mode = "campp_onnx"
        self._primary_encoder_id: str | None = None
        try:
            import onnxruntime as ort

            if not onnx_path.is_file():
                raise FileNotFoundError(onnx_path)
            # 先哈希（含 external data）再建 session，ID 对应实际加载的权重字节。
            model_id = _model_id(onnx_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            (inp,) = session.get_inputs()
            if inp.type != "tensor(float)" or len(inp.shape) != 3 or inp.shape[-1] != 80:
                raise ValueError("预期 CAM++ 输入为 tensor(float) [batch, frames, 80]。")
            outputs = session.get_outputs()
            if not outputs:
                raise ValueError("CAM++ ONNX 无输出。")
            out_shape = outputs[0].shape
            if len(out_shape) not in (1, 2) or (
                isinstance(out_shape[-1], int) and out_shape[-1] != 192
            ):
                raise ValueError("预期 CAM++ 输出形状为 [batch, 192] 或 [192]。")
            meta = session.get_modelmeta().custom_metadata_map
            if meta.get("sample_rate", "16000") != "16000":
                raise ValueError("预期 16 kHz CAM++ 权重。")
            self._normalize_samples = meta.get("normalize_samples", "1").lower() not in {
                "0",
                "false",
            }
            self._input_name = inp.name
            # 加载期探活：NaN/全零权重或异形图在启动期暴露，不拖到每个请求。
            probe = session.run(None, {self._input_name: np.zeros((1, 100, 80), dtype=np.float32)})[
                0
            ]
            _unit_vector(probe)
            self._primary_encoder_id = f"campp_onnx:{model_id}"
            self.encoder_id = self._primary_encoder_id
            self.requires_waveform = True
            self.mode = "campp_onnx"
            self._session = session
        except Exception as exc:
            if fallback is None:
                raise ModelLoadError(f"CAM++ ONNX 权重加载失败，请检查 {onnx_path.name}。") from exc
            logger.warning("未加载 CAM++，启用显式配置的本地备用模型。")
            self.mode = "local_mock_fallback"
            self.encoder_id = fallback.encoder_id
            # 初始化即降级时实际坐标系就是 fallback；primary 指向 fallback，
            # 模板查找与分数降级判定据此走 fallback 路径而非冒充 ONNX。
            self._primary_encoder_id = fallback.encoder_id
            self._primary_mode = "local_mock_fallback"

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
            self._locked_primary = True
            self._last_mode = self._primary_mode
            self._last_encoder_id = self._primary_encoder_id
            return vec, self._primary_mode, self._primary_encoder_id
        except Exception as exc:
            if self._fallback is None:
                raise ModelLoadError("远程声纹推理失败。") from exc
            if self._locked_primary:
                raise ModelLoadError(
                    "远程声纹服务异常，禁止在同一实例中切换至不同向量空间的本地备用编码器。"
                ) from exc
            vec = self._fallback.extract_embedding(mel)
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
        mel = log_mel if log_mel is not None else extract_log_mel(wav, sample_rate=sample_rate)
        return self.extract_embedding_with_meta(mel)


def create_campp_adapter(settings: Settings) -> CAMPlusPlusAdapter:
    """auto 仅在未配置外部模型时选择本地编码器。指定模型后，失败即报告错误。"""
    mode = settings.campp_mode
    if mode == "onnx" or (mode == "auto" and settings.campp_onnx_path.strip()):
        return OnnxCAMPlusPlusAdapter(Path(settings.campp_onnx_path))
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
