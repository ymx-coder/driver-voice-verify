"""预训练 CAM++、本地轻量模型与 HTTP 声纹服务共用的 192 维编码接口。"""

from __future__ import annotations

import hashlib
import logging
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

import httpx
import numpy as np
import torch

from driver_voice_verify.audio.campp_features import extract_campp_fbank
from driver_voice_verify.audio.features import extract_log_mel
from driver_voice_verify.config import Settings
from driver_voice_verify.exceptions import ModelLoadError
from driver_voice_verify.models.speaker_encoder import LightCAMPlusPlusEncoder

logger = logging.getLogger("driver_voice_verify.adapters.camplusplus")


def _model_id(path: Path) -> str:
    """模型权重变化时阻止沿用上一个编码器的模板和校准阈值。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()[:16]


def _unit_vector(raw: np.ndarray) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32)
    if arr.shape == (1, 192):
        vec = arr[0]
    elif arr.shape == (192,):
        vec = arr
    else:
        raise ModelLoadError(f"声纹编码器输出形状无效，预期 (192,) 或 (1, 192)，实际为 {arr.shape}。")
    if not np.isfinite(vec).all():
        raise ModelLoadError("声纹编码器输出包含 NaN 或 Inf 非有限值。")
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ModelLoadError("声纹编码器必须输出有效的 192 维非零向量。")
    return vec / norm


class CAMPlusPlusAdapter(ABC):
    """192 维 L2 归一化声纹向量提取统一接口。"""

    mode: str = "local_mock"
    embedding_dim: int = 192

    requires_waveform = False
    encoder_id = "custom"

    def extract_waveform(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
        log_mel: np.ndarray | None = None,
    ) -> np.ndarray:
        """本地模型可复用播报过滤频谱。预训练模型需从原始 PCM 另提特征。"""
        mel = log_mel if log_mel is not None else extract_log_mel(waveform, sample_rate=sample_rate)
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
        return np.stack([self.extract_embedding(m) for m in log_mel_batch], axis=0)


class LocalCAMPlusPlusMockAdapter(CAMPlusPlusAdapter):
    """离线本地 192 维 CAM++ 风格声纹编码器（未加载预训练官方 CAM++ 权重时使用）。"""

    def __init__(self, checkpoint_path: Path | None = None, *, n_mels: int = 64) -> None:
        self.mode = "local_mock"
        self.embedding_dim = 192
        self._model = LightCAMPlusPlusEncoder(n_mels=n_mels, embedding_dim=192)
        # 未加载权重时为每个实例生成唯一 encoder_id（保留 :untrained 后缀），防止跨进程随机权重混用模板
        self.encoder_id = f"local_mock:{uuid.uuid4().hex[:12]}:untrained"
        self._loaded_checkpoint = False
        if checkpoint_path and Path(checkpoint_path).exists():
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self._model.load_state_dict(state)
            self._loaded_checkpoint = True
            self.encoder_id = f"local_mock:{_model_id(Path(checkpoint_path))}"
        self._model.eval()

    @property
    def has_trained_weights(self) -> bool:
        return self._loaded_checkpoint

    @torch.no_grad()
    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.asarray(log_mel, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
        emb = self._model(tensor)[0].cpu().numpy().astype(np.float32)
        return _unit_vector(emb)

    @torch.no_grad()
    def extract_batch(self, log_mel_batch: np.ndarray) -> np.ndarray:
        arr = np.asarray(log_mel_batch, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"批量频谱输入必须为三维 (N, F, T)，实际为 {arr.shape}。")
        if len(arr) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)
        if not np.isfinite(arr).all():
            raise ModelLoadError("批量声纹输入包含 NaN 或 Inf 非有限值。")
        tensor = torch.from_numpy(arr).unsqueeze(1)
        out = self._model(tensor).cpu().numpy().astype(np.float32)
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
        try:
            import onnxruntime as ort

            if not onnx_path.is_file():
                raise FileNotFoundError(onnx_path)
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            session = ort.InferenceSession(
                str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            (inp,) = session.get_inputs()
            if len(inp.shape) != 3 or inp.shape[-1] != 80:
                raise ValueError("预期 CAM++ 输入为 [batch, frames, 80]。")
            out_shape = session.get_outputs()[0].shape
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
            self.encoder_id = f"campp_onnx:{_model_id(onnx_path)}"
            self.requires_waveform = True
            self.mode = "campp_onnx"
            self._session = session
        except Exception as exc:
            if fallback is None:
                raise ModelLoadError(f"CAM++ ONNX 权重加载失败，请检查 {onnx_path.name}。") from exc
            logger.warning("未加载 CAM++，启用显式配置的本地备用模型。")
            self.mode = "local_mock_fallback"
            self.encoder_id = fallback.encoder_id

    def extract_waveform(
        self,
        waveform: np.ndarray,
        *,
        sample_rate: int = 16000,
        log_mel: np.ndarray | None = None,
    ) -> np.ndarray:
        if self._session is None:
            return super().extract_waveform(waveform, sample_rate=sample_rate, log_mel=log_mel)
        fbank = extract_campp_fbank(
            waveform, sample_rate=sample_rate, normalize_samples=self._normalize_samples
        )
        return self.extract_embedding(fbank)

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        if self._session is None:
            assert self._fallback is not None
            return self._fallback.extract_embedding(log_mel)
        if log_mel.ndim != 2 or log_mel.shape[0] != 80:
            raise ValueError("CAM++ 需要 80 维 FBank，请从原始 PCM 调用 extract_waveform。")
        feat = np.ascontiguousarray(log_mel.T[None], dtype=np.float32)
        try:
            output = self._session.run(None, {self._input_name: feat})[0]
        except Exception as exc:
            # 不在单次推理失败后切换编码器。两个模型向量维度相同，坐标系仍然不同。
            raise ModelLoadError("CAM++ 推理失败。") from exc
        return _unit_vector(output)


class EndpointCAMPlusPlusAdapter(CAMPlusPlusAdapter):
    """兼容现有 HTTP 服务约定，服务侧接收 64 维 Log-Mel。

    回退到本地备用模型时不永久覆盖主模式/编码器配置，且严禁在同一实例内将已确立的远程坐标系
    静默切换到本地坐标系进行跨空间点积。
    """

    def __init__(
        self,
        *,
        endpoint_url: str,
        api_key: str,
        fallback: LocalCAMPlusPlusMockAdapter | None = None,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._url = endpoint_url.rstrip("/")
        self._api_key = api_key
        self._fallback = fallback
        self._timeout = timeout_seconds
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

    def extract_embedding_with_meta(self, log_mel: np.ndarray) -> tuple[np.ndarray, str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            with httpx.Client(timeout=self._timeout) as client:
                resp = client.post(
                    self._url,
                    headers=headers,
                    json={"log_mel": np.asarray(log_mel, dtype=np.float32).tolist()},
                )
                resp.raise_for_status()
                body = resp.json()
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
            vec = self._fallback.extract_embedding(log_mel)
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
        mel = log_mel if log_mel is not None else extract_log_mel(waveform, sample_rate=sample_rate)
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
            endpoint_url=settings.campp_endpoint_url, api_key=settings.campp_api_key
        )
    if not settings.campp_local_checkpoint_path.is_file():
        raise ModelLoadError("本地声纹权重缺失，请先训练本地编码器或配置预训练模型。")
    return LocalCAMPlusPlusMockAdapter(settings.campp_local_checkpoint_path, n_mels=settings.n_mels)
