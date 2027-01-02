FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=2

WORKDIR /app

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && apt-get update -o Acquire::Retries=5 \
    && (apt-get install -y --no-install-recommends ffmpeg curl ca-certificates || apt-get install -y --no-install-recommends --fix-missing ffmpeg curl ca-certificates) \
    && groupadd --system appgroup && useradd --system --gid appgroup appuser

# CPU 镜像只使用 PyTorch 官方 CPU 轮子；通过断点续传避免弱网代理中断导致校验失败。
ARG TORCH_VERSION=2.16.0
# 可选：传入官方 wheel 的 sha256 后构建期强校验；未传时至少做 zip 完整性校验
ARG TORCH_WHEEL_SHA256=""
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    set -e; \
    WHL="torch-${TORCH_VERSION}%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"; \
    LOCAL_WHL="/root/.cache/pip/torch-${TORCH_VERSION}+cpu-cp312-cp312-manylinux_2_28_x86_64.whl"; \
    URL="https://download.pytorch.org/whl/cpu/${WHL}"; \
    for i in 1 2 3 4 5 6 7 8 9 10; do \
        curl -fL -C - --retry 5 --retry-delay 2 --connect-timeout 20 -o "${LOCAL_WHL}" "${URL}" && break; \
        echo "Retrying torch wheel download ($i/10)..."; sleep 2; \
    done; \
    if [ -n "${TORCH_WHEEL_SHA256}" ]; then echo "${TORCH_WHEEL_SHA256}  ${LOCAL_WHL}" | sha256sum -c -; fi; \
    python -c "import zipfile,sys; z=zipfile.ZipFile(sys.argv[1]); bad=z.testzip(); sys.exit(1 if bad else 0)" "${LOCAL_WHL}"; \
    python -m pip install --no-deps "${LOCAL_WHL}"; \
    python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VERSION}+cpu" --no-deps

COPY requirements.txt pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    python -m pip install av==19.1.0 -r requirements.txt || python -m pip install av==19.1.0 -r requirements.txt

COPY src ./src
COPY scripts ./scripts
# 冻结已选用的过滤权重、验证集阈值与同编码器校准双阈值，两个 ONNX 模型通过只读卷提供。
COPY checkpoints/tiny_audio_cnn.pt checkpoints/train_summary.json checkpoints/calibration_thresholds.json ./checkpoints/

RUN mkdir -p /app/data /app/reports /app/tokenizer-cache && chown -R appuser:appgroup /app/data /app/reports /app/tokenizer-cache

USER appuser

EXPOSE 8090

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/healthz', timeout=3)"

CMD ["uvicorn", "driver_voice_verify.api.app:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8090"]
