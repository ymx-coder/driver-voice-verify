"""分层异常体系。"""

from __future__ import annotations


class VoiceVerifyError(Exception):
    """领域基础异常。"""

    status_code: int = 500
    error_code: str = "VOICE_VERIFY_ERROR"

    def __init__(self, message: str, *, details: dict[str, object] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AudioValidationError(VoiceVerifyError):
    """音频格式、体积、路径或时长超出安全边界。"""

    status_code = 422
    error_code = "AUDIO_VALIDATION_ERROR"


class AudioDecodeError(VoiceVerifyError):
    """FFmpeg 解码失败或超时。"""

    status_code = 400
    error_code = "AUDIO_DECODE_ERROR"


class TemplateDataError(AudioValidationError):
    """模板数据损坏/解密失败，与编码器坐标系不匹配严格区分。"""

    status_code = 422
    error_code = "TEMPLATE_DATA_ERROR"


class EncoderMismatchError(AudioValidationError):
    """模板与当前主编码器坐标系不匹配。"""

    error_code = "ENCODER_MISMATCH"


class DriverNotEnrolledError(VoiceVerifyError):
    """目标司机尚未注册声纹模板。"""

    status_code = 404
    error_code = "DRIVER_NOT_ENROLLED"


class ModelLoadError(VoiceVerifyError):
    """模型权重缺失或加载异常。"""

    status_code = 503
    error_code = "MODEL_LOAD_ERROR"
