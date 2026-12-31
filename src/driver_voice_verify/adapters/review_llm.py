"""人工复核辅助 LLM 适配层（兼容 OpenAI / vLLM 端点；无密钥或网络异常时自动切 Mock）。"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

from driver_voice_verify.adapters.camplusplus import (
    post_json_limited,
    validate_max_response_bytes,
    validate_timeout_seconds,
)
from driver_voice_verify.config import Settings, secret_value

logger = logging.getLogger("driver_voice_verify.adapters.review_llm")

DEFAULT_MAX_RESPONSE_BYTES = 1_000_000


def _extract_content_text(raw_content: Any) -> str:
    """提取 OpenAI-compatible message.content 的文本。

    content 可能是字符串，也可能是 parts 列表。非文本结构明确抛错走降级，
    禁止 str() 把 Python repr 当复核说明入库。
    """
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, dict) and item.get("type") in {"image_url", "input_audio"}:
                raise ValueError("复核服务 content 含非文本 part，拒绝静默丢弃。")
            else:
                raise ValueError(f"复核服务 content part 结构无法解析: {type(item).__name__}。")
        return "".join(parts).strip()
    raise ValueError(f"复核服务 content 类型无法解析: {type(raw_content).__name__}。")


class ReviewLLMClient(ABC):
    """根据实际校准区间给复核员提供提示。模型输出不参与身份决策。"""

    mode: str = "mock"

    @abstractmethod
    def generate_review_note(
        self,
        *,
        driver_id: str,
        cosine_similarity: float,
        natural_speech_prob: float,
        reject_threshold: float,
        accept_threshold: float,
    ) -> str:
        """生成人工复核摘要提示。"""

    def generate_review_note_with_source(
        self,
        *,
        driver_id: str,
        cosine_similarity: float,
        natural_speech_prob: float,
        reject_threshold: float,
        accept_threshold: float,
    ) -> tuple[str, str]:
        """返回 (复核摘要文本, 本次实际来源模式)，避免多次请求之间互相污染实例状态。"""
        note = self.generate_review_note(
            driver_id=driver_id,
            cosine_similarity=cosine_similarity,
            natural_speech_prob=natural_speech_prob,
            reject_threshold=reject_threshold,
            accept_threshold=accept_threshold,
        )
        return note, self.mode


class MockReviewLLMClient(ReviewLLMClient):
    """离线确定性复核摘要生成器（mock 模式）。"""

    def __init__(self) -> None:
        self.mode = "mock"

    def generate_review_note(
        self,
        *,
        driver_id: str,
        cosine_similarity: float,
        natural_speech_prob: float,
        reject_threshold: float,
        accept_threshold: float,
    ) -> str:
        return (
            f"司机 {driver_id} 当前语音片段自然对话置信度 {natural_speech_prob:.2f}，"
            f"与注册模板余弦相似度 {cosine_similarity:.3f}，落入人工复核区间"
            f"[{reject_threshold:.2f}, {accept_threshold:.2f})。"
            "严禁自动更新声纹模板。请通过授权流程补采单人语音并核对身份，避免只依据分数结案。"
        )


class OpenAICompatibleReviewLLMClient(ReviewLLMClient):
    """对接 OpenAI-compatible / vLLM `/v1/chat/completions`，失败或空响应时按次独立回退 Mock。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 15.0,
        max_tokens: int = 160,
        max_chars: int = 300,
        max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
        fallback: MockReviewLLMClient | None = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("base_url 必须为非空字符串。")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model 必须为非空字符串。")
        for _name, _value in (("max_tokens", max_tokens), ("max_chars", max_chars)):
            if isinstance(_value, bool) or not isinstance(_value, int) or _value <= 0:
                raise ValueError(f"{_name} 必须为正整数，收到 {_value!r}。")
        self._base_url = base_url.rstrip("/")
        if self._base_url.endswith("/chat/completions"):
            self._base_url = self._base_url[: -len("/chat/completions")]
        self._api_key = api_key
        self._model = model
        self._timeout = validate_timeout_seconds(timeout_seconds)
        self._max_response_bytes = validate_max_response_bytes(max_response_bytes)
        self._max_tokens = max(16, int(max_tokens))
        self._max_chars = max(40, int(max_chars))
        self._fallback = fallback or MockReviewLLMClient()
        self._last_mode = "openai_compatible"

    @property
    def mode(self) -> str:
        return self._last_mode

    def generate_review_note_with_source(
        self,
        *,
        driver_id: str,
        cosine_similarity: float,
        natural_speech_prob: float,
        reject_threshold: float,
        accept_threshold: float,
    ) -> tuple[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {
            "model": self._model,
            "temperature": 0.0,
            "max_tokens": self._max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": "你是网约车声纹风控复核助手，请用不超过 80 字中文说明灰区复核要点，强调不自动写入模板。",
                },
                {
                    "role": "user",
                    "content": (
                        # 提示只需分数与判定区间，无需向外部服务发送司机标识。
                        f"cosine={cosine_similarity:.3f}, "
                        f"natural_prob={natural_speech_prob:.2f}, "
                        f"band=[{reject_threshold:.2f}, {accept_threshold:.2f})"
                    ),
                },
            ],
        }
        try:
            body = post_json_limited(
                f"{self._base_url}/chat/completions",
                headers=headers,
                payload=payload,
                timeout_seconds=self._timeout,
                max_response_bytes=self._max_response_bytes,
            )
            if not isinstance(body, dict):
                raise ValueError("复核服务响应不是 JSON 对象。")
            choices = body.get("choices")
            if not isinstance(choices, list) or not choices:
                raise ValueError("复核服务响应缺少 choices。")
            choice = choices[0] if isinstance(choices[0], dict) else {}
            if choice.get("finish_reason") not in (None, "stop"):
                raise ValueError(
                    f"复核服务响应未正常结束（finish_reason={choice.get('finish_reason')!r}），拒绝截断备注。"
                )
            message = choice.get("message")
            if not isinstance(message, dict) or "content" not in message:
                raise ValueError("复核服务响应缺少 message.content。")
            if message.get("refusal") or message.get("tool_calls"):
                raise ValueError("复核服务返回 refusal/tool_calls，拒绝当作复核备注。")
            content = _extract_content_text(message["content"])
            if content:
                self._last_mode = "openai_compatible"
                return content[: self._max_chars], "openai_compatible"
            logger.warning("复核摘要服务返回空内容，本次回退至本地说明。")
        except Exception as exc:
            logger.warning("复核摘要服务异常，本次回退至本地说明 (%s)。", type(exc).__name__)
        self._last_mode = "mock_fallback"
        note = self._fallback.generate_review_note(
            driver_id=driver_id,
            cosine_similarity=cosine_similarity,
            natural_speech_prob=natural_speech_prob,
            reject_threshold=reject_threshold,
            accept_threshold=accept_threshold,
        )
        return note, "mock_fallback"

    def generate_review_note(
        self,
        *,
        driver_id: str,
        cosine_similarity: float,
        natural_speech_prob: float,
        reject_threshold: float,
        accept_threshold: float,
    ) -> str:
        note, _ = self.generate_review_note_with_source(
            driver_id=driver_id,
            cosine_similarity=cosine_similarity,
            natural_speech_prob=natural_speech_prob,
            reject_threshold=reject_threshold,
            accept_threshold=accept_threshold,
        )
        return note


def create_review_llm_client(settings: Settings) -> ReviewLLMClient:
    """根据配置构建复核助手适配器；无凭证时自动切换 Mock。"""
    mock = MockReviewLLMClient()
    if settings.review_llm_mode == "mock":
        return mock
    has_remote = bool(settings.review_llm_base_url.strip() and secret_value(settings.review_llm_api_key))
    if settings.review_llm_mode == "openai" or (settings.review_llm_mode == "auto" and has_remote):
        return OpenAICompatibleReviewLLMClient(
            base_url=settings.review_llm_base_url or "http://localhost:8000/v1",
            api_key=secret_value(settings.review_llm_api_key),
            model=settings.review_llm_model,
            timeout_seconds=float(getattr(settings, "review_llm_timeout_seconds", 15.0)),
            max_response_bytes=int(
                getattr(settings, "review_llm_max_response_bytes", DEFAULT_MAX_RESPONSE_BYTES)
            ),
            fallback=mock,
        )
    return mock
