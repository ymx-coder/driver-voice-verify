"""测试环境隔离：清除污染 Settings() 的环境变量并禁用 .env 读取（第97条）。

需要特定环境变量的测试用 monkeypatch.setenv 在本 fixture 之后自行设置；
显式传 _env_file=路径 的测试不受影响（init 参数优先于 model_config）。
"""

import pytest

_SETTINGS_ENV_KEYS = [
    "JOB_DB_HOST", "CAMPP_THREADS",
    "APP_ENV", "API_AUTH_TOKEN", "REVIEWER_API_TOKEN", "REVIEWER_ID",
    "TEMPLATE_ENCRYPTION_KEY", "VAD_MODE", "SILERO_VAD_ONNX_PATH",
    "CAMPP_MODE", "CAMPP_ONNX_PATH", "CAMPP_ENDPOINT_URL",
    "REVIEW_LLM_MODE", "REVIEW_LLM_URL", "REVIEW_LLM_BASE_URL", "THRESHOLD_MODE",
    "VERIFY_REJECT_THRESHOLD", "VERIFY_ACCEPT_THRESHOLD",
    "FILTER_THRESHOLD", "INFERENCE_CONCURRENCY", "STORE_DB_PATH",
    "DATA_DIR", "LOG_LEVEL", "CALIBRATION_THRESHOLDS_PATH",
]


@pytest.fixture(autouse=True)
def _isolate_settings_env(monkeypatch: pytest.MonkeyPatch):
    for key in _SETTINGS_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    from driver_voice_verify.config import Settings

    original = Settings.model_config.get("env_file")
    Settings.model_config["env_file"] = None
    yield
    Settings.model_config["env_file"] = original
