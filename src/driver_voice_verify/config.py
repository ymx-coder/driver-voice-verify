"""集中配置管理（Pydantic Settings）。

密钥字段使用 SecretStr，repr/model_dump/model_dump_json 均只显示掩码；
需要明文时显式调用 secret_value()，避免日志或调试输出顺带泄露。
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("driver_voice_verify.config")

REVIEWER_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$"
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"}
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def secret_value(value: SecretStr | str | None) -> str:
    """显式取出密钥明文（已 strip）；普通 str 输入原样 strip 后返回，兼容旧调用方。"""
    if value is None:
        return ""
    if isinstance(value, SecretStr):
        return value.get_secret_value().strip()
    return str(value).strip()


def _check_visible_ascii_token(name: str, value: str) -> None:
    """令牌必须是可见 ASCII（0x21-0x7E）：含中文/空格/换行的令牌无法经 Bearer 头传输，
    若放行只会表现为启动正常、全请求 401，故在启动期直接拒绝。"""
    if value and any(not (0x21 <= ord(ch) <= 0x7E) for ch in value):
        raise ValueError(f"{name} 只能包含可见 ASCII 字符（不含空格、换行或非 ASCII 字符）。")


def _check_secret_strength(name: str, value: str) -> None:
    """生产密钥除长度外还须有足够熵：拒绝全同字符、短周期重复与长顺序串。

    判据：不同字符 >= 8、Shannon 熵 >= 2.5 bit/字符、非短周期重复、
    无 >= 12 的连续升/降序片段。随机生成的令牌/十六进制串均可通过。
    """
    if len(set(value)) < 8:
        raise ValueError(f"生产环境 {name} 字符多样性不足（不同字符少于 8 个），请使用随机生成值。")
    counts = Counter(value)
    entropy = -sum((n / len(value)) * math.log2(n / len(value)) for n in counts.values())
    if entropy < 2.5:
        raise ValueError(f"生产环境 {name} 熵过低，请使用随机生成值。")
    for period in range(1, len(value) // 2 + 1):
        if all(value[i] == value[i % period] for i in range(len(value))):
            raise ValueError(f"生产环境 {name} 为短周期重复串，请使用随机生成值。")
    run = 1
    for prev, cur in zip(value, value[1:], strict=False):
        if abs(ord(cur) - ord(prev)) == 1:
            run += 1
            if run >= 12:
                raise ValueError(f"生产环境 {name} 含长顺序片段，请使用随机生成值。")
        else:
            run = 1


def validate_production_secrets(settings: Settings) -> None:
    """复核一份 Settings 的凭据边界。

    Settings 构造期已校验一次；create_app 对外层 settings 与 pipeline.settings
    再各调用一次，防止构造后字段被改写绕过生产检查（bug 28）。
    """
    api_token = secret_value(settings.api_auth_token)
    reviewer = secret_value(settings.reviewer_api_token)
    enc_key = secret_value(settings.template_encryption_key)
    _check_visible_ascii_token("API_AUTH_TOKEN", api_token)
    _check_visible_ascii_token("REVIEWER_API_TOKEN", reviewer)
    _check_visible_ascii_token("CAMPP_API_KEY", secret_value(settings.campp_api_key))
    _check_visible_ascii_token("REVIEW_LLM_API_KEY", secret_value(settings.review_llm_api_key))
    if enc_key and any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in enc_key):
        raise ValueError("TEMPLATE_ENCRYPTION_KEY 不得包含控制字符。")
    if reviewer and (not api_token or reviewer == api_token):
        raise ValueError("复核服务与上游受理服务必须使用独立凭据")
    _named_secrets = [
        ("API_AUTH_TOKEN", api_token),
        ("REVIEWER_API_TOKEN", reviewer),
        ("TEMPLATE_ENCRYPTION_KEY", enc_key),
        ("CAMPP_API_KEY", secret_value(settings.campp_api_key)),
        ("REVIEW_LLM_API_KEY", secret_value(settings.review_llm_api_key)),
    ]
    for _i, (_n1, _v1) in enumerate(_named_secrets):
        for _n2, _v2 in _named_secrets[_i + 1 :]:
            if _v1 and _v1 == _v2:
                raise ValueError(f"禁止将 {_n1} 与 {_n2} 设为相同值，跨服务密钥必须独立。")
    if settings.app_env != "production":
        return
    if len(api_token) < 24:
        raise ValueError("APP_ENV=production 要求配置不少于 24 字符的 API_AUTH_TOKEN。")
    if len(enc_key) < 24:
        raise ValueError("APP_ENV=production 要求配置不少于 24 字符的 TEMPLATE_ENCRYPTION_KEY。")
    if reviewer and len(reviewer) < 24:
        raise ValueError("生产复核令牌长度不足")
    if enc_key == api_token:
        raise ValueError("生产环境禁止将 TEMPLATE_ENCRYPTION_KEY 与 API_AUTH_TOKEN 设为相同值。")
    if reviewer and enc_key == reviewer:
        raise ValueError(
            "生产环境禁止将 TEMPLATE_ENCRYPTION_KEY 与 REVIEWER_API_TOKEN 设为相同值。"
        )
    _check_secret_strength("API_AUTH_TOKEN", api_token)
    _check_secret_strength("TEMPLATE_ENCRYPTION_KEY", enc_key)
    if reviewer:
        _check_secret_strength("REVIEWER_API_TOKEN", reviewer)


def _validate_external_url(name: str, url: str, *, production: bool) -> None:
    """外部推理/LLM URL scheme 校验：只允许 http/https；生产环境外部地址必须 https，
    本机回环地址（localhost/127.0.0.1/::1）例外，避免明文外发声纹与密钥。"""
    url = url.strip()
    if not url:
        return
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"{name} 必须是含主机名的 http/https URL。")
    try:
        _port = parts.port
    except ValueError as exc:
        raise ValueError(f"{name} 端口非法。") from exc
    if parts.username or parts.password:
        raise ValueError(f"{name} 不得包含 userinfo 凭据，请使用独立密钥配置。")
    if parts.query or parts.fragment:
        raise ValueError(f"{name} 不得包含 query/fragment。")
    if production and parts.scheme != "https" and parts.hostname.lower() not in _LOCAL_HOSTS:
        raise ValueError(f"生产环境 {name} 必须使用 https（本机回环地址除外）。")


class Settings(BaseSettings):
    """声纹核验与导航播报过滤服务配置。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        validate_assignment=True,
    )

    app_env: Literal["development", "production"] = Field(default="development")
    api_auth_token: SecretStr = Field(default=SecretStr(""))
    reviewer_api_token: SecretStr = Field(default=SecretStr(""))
    reviewer_id: str = Field(default="demo-reviewer", pattern=REVIEWER_ID_PATTERN)
    template_encryption_key: SecretStr = Field(default=SecretStr(""))

    ffmpeg_bin: str = Field(default="ffmpeg")
    audio_decoder_backend: Literal["pyav", "ffmpeg_cli"] = Field(default="pyav")
    sample_rate: int = Field(default=16000, ge=16000, le=16000)
    segment_seconds: float = Field(default=3.0, gt=0.5, le=15.0)
    n_mels: int = Field(default=64, ge=64, le=64)
    n_fft: int = Field(default=512, gt=0, le=8192)
    win_length: int = Field(default=400, gt=0, le=8192)
    hop_length: int = Field(default=320, ge=40, le=8192)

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
    campp_threads: int = Field(default=1, ge=1)
    campp_onnx_path: str = Field(default="")
    campp_local_checkpoint_path: Path = Field(
        default=PROJECT_ROOT / "checkpoints" / "campp_local_192.pt"
    )
    campp_endpoint_url: str = Field(default="")
    campp_api_key: SecretStr = Field(default=SecretStr(""))
    embedding_dim: int = Field(default=192, ge=192, le=192)
    campp_timeout_seconds: float = Field(default=10.0, gt=0.0, le=120.0)
    campp_max_response_bytes: int = Field(default=1_000_000, ge=1024, le=50_000_000)

    review_llm_mode: Literal["auto", "openai", "mock"] = Field(default="auto")
    review_llm_base_url: str = Field(default="")
    review_llm_api_key: SecretStr = Field(default=SecretStr(""))
    review_llm_model: str = Field(default="Qwen2.5-7B-Instruct")
    review_llm_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    review_llm_max_response_bytes: int = Field(default=1_000_000, ge=1024, le=50_000_000)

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
    # deletion_audit 保留期（天）：到期审计行在建库/删除时清理，避免永久留存（bug 39）。
    deletion_audit_retention_days: int = Field(default=365, ge=1, le=3650)

    log_level: str = Field(default="INFO")
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8090, ge=1, le=65535)

    @model_validator(mode="before")
    @classmethod
    def _blank_filter_threshold_is_unset(cls, data: object) -> object:
        # Compose supplies an empty string when FILTER_THRESHOLD is omitted.
        # Removing only this field preserves the training-summary default.
        if isinstance(data, dict) and data.get("filter_threshold") == "":
            data = {key: value for key, value in data.items() if key != "filter_threshold"}
        return data

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, value: object) -> object:
        """非法日志级别启动期报错，不再静默降级为 INFO（bug 51）。"""
        if isinstance(value, str):
            normalized = value.strip().upper()
            if normalized not in _VALID_LOG_LEVELS:
                raise ValueError(
                    f"LOG_LEVEL 非法: {value!r}，可选 DEBUG/INFO/WARNING/ERROR/CRITICAL。"
                )
            return normalized
        return value

    @field_validator("reviewer_id", mode="before")
    @classmethod
    def _validate_reviewer_id(cls, value: object) -> object:
        if isinstance(value, str) and not re.fullmatch(REVIEWER_ID_PATTERN, value):
            raise ValueError("REVIEWER_ID 只能包含字母、数字、_、.、-，长度 1-64。")
        return value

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

        validate_production_secrets(self)
        production = self.app_env == "production"
        _validate_external_url("CAMPP_ENDPOINT_URL", self.campp_endpoint_url, production=production)
        _validate_external_url(
            "REVIEW_LLM_BASE_URL", self.review_llm_base_url, production=production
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
                if isinstance(raw_thr, bool) or not isinstance(raw_thr, (int, float, str)):
                    raise ValueError("train_summary.json 中过滤阈值类型无效。")
                thr_val = float(raw_thr)
            except (
                OSError,
                json.JSONDecodeError,
                TypeError,
                ValueError,
                OverflowError,  # 超大整数 float() 转换溢出
                RecursionError,  # 深层嵌套 JSON 解析递归溢出
            ) as exc:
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
