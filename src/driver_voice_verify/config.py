"""集中配置管理（Pydantic Settings）。"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("driver_voice_verify.config")


class Settings(BaseSettings):
    """声纹核验与导航播报过滤服务配置。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "production"] = Field(default="development")
    api_auth_token: str = Field(default="")
    reviewer_api_token: str = Field(default="")
    reviewer_id: str = Field(default="demo-reviewer", min_length=2, max_length=64)
    template_encryption_key: str = Field(default="")

    ffmpeg_bin: str = Field(default="ffmpeg")
    audio_decoder_backend: Literal["pyav", "ffmpeg_cli"] = Field(default="pyav")
    sample_rate: int = Field(default=16000, ge=16000, le=16000)
    segment_seconds: float = Field(default=3.0, gt=0.5, le=15.0)
    n_mels: int = Field(default=64, ge=64, le=64)
    n_fft: int = Field(default=512, gt=0)
    win_length: int = Field(default=400, gt=0)
    hop_length: int = Field(default=320, gt=0)

    max_audio_file_mb: float = Field(default=20.0, gt=0.1, le=200.0)
    max_audio_duration_seconds: float = Field(default=60.0, gt=1.0, le=600.0)
    ffmpeg_timeout_seconds: float = Field(default=10.0, gt=1.0, le=120.0)

    vad_mode: Literal["auto", "onnx", "mock"] = Field(default="auto")
    silero_vad_onnx_path: str = Field(default="")
    min_speech_seconds: float = Field(default=0.4, ge=0.1, le=3.0)
    inference_concurrency: int = Field(default=2, ge=1, le=32)

    filter_checkpoint_path: Path = Field(default=PROJECT_ROOT / "checkpoints" / "tiny_audio_cnn.pt")
    filter_threshold: float = Field(default=0.50, ge=0.05, le=0.95)

    campp_mode: Literal["auto", "onnx", "endpoint", "local_mock"] = Field(default="auto")
    campp_onnx_path: str = Field(default="")
    campp_local_checkpoint_path: Path = Field(
        default=PROJECT_ROOT / "checkpoints" / "campp_local_192.pt"
    )
    campp_endpoint_url: str = Field(default="")
    campp_api_key: str = Field(default="")
    embedding_dim: int = Field(default=192, ge=192, le=192)

    review_llm_mode: Literal["auto", "openai", "mock"] = Field(default="auto")
    review_llm_base_url: str = Field(default="")
    review_llm_api_key: str = Field(default="")
    review_llm_model: str = Field(default="Qwen2.5-7B-Instruct")

    threshold_mode: Literal["fixed", "calibrated"] = "fixed"
    verify_reject_threshold: float = Field(default=0.38, ge=0.0, le=1.0)
    verify_accept_threshold: float = Field(default=0.62, ge=0.0, le=1.0)
    calibration_thresholds_path: Path = Field(
        default=PROJECT_ROOT / "checkpoints" / "calibration_thresholds.json"
    )

    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    audio_root: Path | None = Field(default=None)
    checkpoints_dir: Path = Field(default=PROJECT_ROOT / "checkpoints")
    reports_dir: Path = Field(default=PROJECT_ROOT / "reports")
    store_db_path: Path = Field(default=PROJECT_ROOT / "data" / "voice_verify.sqlite3")

    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8090, ge=1, le=65535)

    @model_validator(mode="after")
    def validate_inference_config(self) -> Self:
        """校验声学前端、安全凭据边界，并在未显式覆盖时读取验证集播报过滤阈值。"""
        if self.sample_rate <= 0 or self.n_mels <= 0:
            raise ValueError("sample_rate 和 n_mels 必须为正整数。")
        if self.win_length <= 0 or self.hop_length <= 0 or self.n_fft < self.win_length:
            raise ValueError("声学参数须满足 n_fft >= win_length > 0 且 hop_length > 0。")
        if math.ceil(self.min_speech_seconds * self.sample_rate) > math.floor(
            self.segment_seconds * self.sample_rate
        ):
            raise ValueError("最短语音采样点数不可超过切分窗口采样点数。")

        api_token = self.api_auth_token.strip()
        reviewer = self.reviewer_api_token.strip()
        enc_key = self.template_encryption_key.strip()
        if reviewer and (not api_token or reviewer == api_token):
            raise ValueError("复核服务与上游受理服务必须使用独立凭据")
        if reviewer and self.app_env == "production" and len(reviewer) < 24:
            raise ValueError("生产复核令牌长度不足")
        if self.app_env == "production":
            if len(api_token) < 24:
                raise ValueError("APP_ENV=production 要求配置不少于 24 字符的 API_AUTH_TOKEN。")
            if len(enc_key) < 24:
                raise ValueError(
                    "APP_ENV=production 要求配置不少于 24 字符的 TEMPLATE_ENCRYPTION_KEY。"
                )
            if enc_key == api_token:
                raise ValueError(
                    "生产环境禁止将 TEMPLATE_ENCRYPTION_KEY 与 API_AUTH_TOKEN 设为相同值。"
                )
            if reviewer and enc_key == reviewer:
                raise ValueError(
                    "生产环境禁止将 TEMPLATE_ENCRYPTION_KEY 与 REVIEWER_API_TOKEN 设为相同值。"
                )
        if self.verify_reject_threshold >= self.verify_accept_threshold:
            raise ValueError("声纹拒绝阈值必须低于接受阈值。")
        if self.min_speech_seconds > self.segment_seconds:
            raise ValueError("最短语音时长不可超过切分窗口。")
        summary = self.filter_checkpoint_path.with_name("train_summary.json")
        if "filter_threshold" not in self.model_fields_set and summary.is_file():
            try:
                report = json.loads(summary.read_text(encoding="utf-8"))
                if not isinstance(report, dict):
                    raise ValueError("训练摘要根节点必须为 JSON 对象。")
                tiny_section = report.get("tiny_audio_cnn") or {}
                if not isinstance(tiny_section, dict):
                    raise ValueError("train_summary.json 中 tiny_audio_cnn 字段格式无效。")
                raw_thr = tiny_section.get("val_tuned_filter_threshold", self.filter_threshold)
                thr_val = float(raw_thr)
            except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning(
                    "读取训练摘要 %s 失败（%s），继续使用默认过滤阈值 %.2f。",
                    summary,
                    exc,
                    self.filter_threshold,
                )
            else:
                if not (math.isfinite(thr_val) and 0.05 <= thr_val <= 0.95):
                    raise ValueError("训练报告中的过滤阈值无效。")
                self.filter_threshold = thr_val
        return self


def get_settings() -> Settings:
    """读取当前配置。"""
    return Settings()
