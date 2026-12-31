"""声纹校准、模板库与端到端核验导出。"""

from driver_voice_verify.verification.calibrator import (
    ThresholdEvalResult,
    build_driver_verification_pairs,
    compute_eer,
    evaluate_dual_thresholds,
    load_calibrated_thresholds,
    recommend_dual_thresholds_on_calibration,
    save_calibrated_thresholds,
)
from driver_voice_verify.verification.pipeline import DriverVoiceVerificationPipeline
from driver_voice_verify.verification.template_store import VoiceTemplateStore

__all__ = [
    "DriverVoiceVerificationPipeline",
    "ThresholdEvalResult",
    "VoiceTemplateStore",
    "build_driver_verification_pairs",
    "compute_eer",
    "evaluate_dual_thresholds",
    "load_calibrated_thresholds",
    "recommend_dual_thresholds_on_calibration",
    "save_calibrated_thresholds",
]
