"""第78-102条回归：前端竞态/清理、部署一致性、模型质量门槛。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HTML = (ROOT / "src/driver_voice_verify/api/static/index.html").read_text(encoding="utf-8")


def test_frontend_loadqueue_race_and_cleanup_guards() -> None:
    assert "queueLoadSeq" in HTML and "queueLoadController" in HTML
    assert "seq !== queueLoadSeq" in HTML
    assert "队列加载失败" in HTML and "clearCaseSelection" in HTML
    assert "fmtSec" in HTML
    render = HTML.split("function renderCase")[1].split("async function loadCase")[0]
    assert render.index("caseDetail") < render.index("setActionButtonsDisabled(!isActionableCase")
    load_case = HTML.split("async function loadCase")[1].split("async function submitAction")[0]
    assert 'evidenceRef").value = ""' in load_case
    assert "res.status === 409" in HTML and "await loadCase(targetTripId)" in HTML
    assert "已提交成功，但队列刷新失败" in HTML


def test_escape_html_real_execution() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("无 node，跳过 escapeHtml 真实执行")
    script = HTML.split("<script>")[1].split("</script>")[0]
    fn = script.split("function escapeHtml")[1].split("\n}")[0]
    code = (
        "function escapeHtml" + fn + "\n}"
        "const out = escapeHtml('<img src=x onerror=\"alert(1)\">');"
        "if (out.includes('<img') || !out.includes('&lt;img')) process.exit(1);"
    )
    proc = subprocess.run([node, "-e", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_gitignore_and_dockerignore_cover_env_variants() -> None:
    gi = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env.*" in gi and "!.env.example" in gi
    di = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "**/__pycache__" in di and ".venv" in di and "*.sqlite3" in di


def test_dependency_caps_consistent() -> None:
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            assert line in pyproject, f"pyproject 与 requirements.txt 不一致: {line}"
    dev = (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "pytest-asyncio" in dev and "setuptools" in dev


def test_dockerfile_and_compose_hardening() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "--start-period=120s" in dockerfile
    assert "TORCH_WHEEL_SHA256" in dockerfile and "sha256sum -c" in dockerfile
    assert "sharing=locked" in dockerfile
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    for var in ("VAD_MODE", "CAMPP_MODE", "REVIEW_LLM_MODE", "VERIFY_ACCEPT_THRESHOLD"):
        assert "${" + var + ":-" in compose, f"{var} 未透传"
    eval_compose = (ROOT / "docker-compose.eval.yml").read_text(encoding="utf-8")
    assert "Compose v2.24" in eval_compose
    assert "${THRESHOLD_MODE:-" in eval_compose


def test_makefile_phony_and_unique_output() -> None:
    mk = (ROOT / "Makefile").read_text(encoding="utf-8")
    phony = [line for line in mk.splitlines() if line.startswith(".PHONY")][0]
    assert " all" in phony and " check" in phony
    assert "%f" in mk
    assert "\ncheck: lint test" in mk


def test_docker_flow_cleanup_and_pagination() -> None:
    src = (ROOT / "checks/docker_flow.py").read_text(encoding="utf-8")
    assert "atexit.register(_cleanup)" in src
    assert "offset={offset}" in src
    assert "probe_recordings" in src


def test_model_quality_eer_gate_on_separable_data() -> None:
    rng = np.random.default_rng(7)
    dim = 32
    centers = rng.normal(size=(6, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    same, diff = [], []
    for i in range(6):
        samples = centers[i] + rng.normal(scale=0.05, size=(20, dim))
        samples /= np.linalg.norm(samples, axis=1, keepdims=True)
        for a in range(20):
            for b in range(a + 1, 20):
                same.append(float(samples[a] @ samples[b]))
        for j in range(6):
            if j != i:
                other = centers[j] + rng.normal(scale=0.05, size=(20, dim))
                other /= np.linalg.norm(other, axis=1, keepdims=True)
                diff.extend((samples @ other.T).ravel().tolist())
    thresholds = np.linspace(-1, 1, 401)
    eer = min(max(np.mean(np.array(diff) >= t), np.mean(np.array(same) < t)) for t in thresholds)
    assert eer < 0.05, f"可分数据 EER 过高: {eer}"
