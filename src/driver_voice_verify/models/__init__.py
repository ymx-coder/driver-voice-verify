"""模型定义导出。"""

from driver_voice_verify.models.speaker_encoder import (
    ContextAwareMaskBlock,
    CosineMarginClassifier,
    LightCAMPlusPlusEncoder,
)
from driver_voice_verify.models.tiny_audio_cnn import (
    ResidualBlock2D,
    TinyAudioCNN,
    count_parameters,
    count_residual_blocks,
    save_fp32_checkpoint,
)

__all__ = [
    "ContextAwareMaskBlock",
    "CosineMarginClassifier",
    "LightCAMPlusPlusEncoder",
    "ResidualBlock2D",
    "TinyAudioCNN",
    "count_parameters",
    "count_residual_blocks",
    "save_fp32_checkpoint",
]
