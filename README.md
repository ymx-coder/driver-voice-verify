# 网约车司机声纹核验与导航播报过滤原型

**一条 3 秒车内录音，如何在过滤导航播报后完成司机身份核验？**

![真实语音样本的波形、两段VAD时间窗、过滤概率和声纹相似度](docs/architecture.svg)

图中波形来自独立演示样本 `zh-001.wav`。Silero VAD 检出两段语音区间：第一段自然对话概率为 0.9481，通过过滤后进入预训练 CAM++ 提取 192 维声纹并与注册模板计算余弦相似度（0.714）；第二段概率为 0.3781，被过滤器拦截并保留时间戳。该样本仅用于说明管线步骤，不参与身份准确率统计。

[查看公开语音全链路评测](reports/public-audio-onnx-eval/eval_report.md)　/　[查看原始指标 JSON](reports/public-audio-onnx-eval/metrics.json)　/　[查看独立 3 秒读音计时](reports/cpu-speech/eval_report.md)　/　[导入自定义标注录音](docs/labeled-audio.md)

## 先看两道分数与默认策略

| 分数 | 回答的问题 | 当前默认判定 |
| --- | --- | --- |
| `TinyAudioCNN` 自然对话概率 | 该段要不要进入声纹比对 | 达到 `0.65`（由验证集调优并写入 `checkpoints/train_summary.json`）放行；司机与乘客都属于自然对话 |
| 预训练 `CAM++` 余弦相似度 | 该段语音与注册司机是否一致 | 默认加载校准集工件 `checkpoints/calibration_thresholds.json`：`[0.4169, 0.6369)`（低于 `0.4169` 不匹配，区间内转人工复核，达到 `0.6369` 匹配）；亦支持切换固定参考区间 `[0.38, 0.62)` |

**核验与人工复核均严禁自动改写注册模板**，只有显式调用注册接口才会创建新版本模板。

```mermaid
%%{init: {"theme":"base","themeVariables":{"background":"#0a1420","primaryColor":"#123136","primaryTextColor":"#ecfdf5","primaryBorderColor":"#52c5a4","lineColor":"#8a9aaa","secondaryColor":"#302b2b","tertiaryColor":"#182638","edgeLabelBackground":"#182638","fontFamily":"Microsoft YaHei, sans-serif"}}}%%
flowchart TD
    W["车内录音 · FFmpeg / PyAV 解码"] --> S["Silero VAD ONNX 检测语音区间"]
    S --> A["剔除标注的重叠区间<br/>切分 0.4–3.0s 有效窗口"]
    A --> B{"64 维 Log-Mel<br/>TinyAudioCNN"}
    B -->|低于过滤阈值| F["过滤，保留时间戳"]
    B -->|自然对话候选| P["从该段原始 PCM 提取<br/>80 维 Kaldi FBank"]
    P --> E["预训练 CAM++ ONNX<br/>192 维声纹向量"]
    R["司机独立注册录音"] --> T["同编码器加密模板"]
    T --> C{"余弦相似度比对"}
    E --> C
    C -->|低于下界| N["不匹配"]
    C -->|复核区间| H["创建复核工单"]
    C -->|达到上界| Y["匹配"]
    classDef passive fill:#302b2b,stroke:#ffc283,color:#ffe5c2
    classDef output fill:#123136,stroke:#6ce5bd,color:#ddfff2
    class F,H,N passive
    class Y,E output
```

### 核心工程设计与能力边界

- **解码与时间轴。** 默认使用 `PyAV` 进程内调用 FFmpeg C 库（`libavformat`/`libavcodec`/`libswresample`）将输入转为 16 kHz 单声道 PCM，可切换至 `ffmpeg_cli` 子进程对照。`Silero VAD ONNX` 按录音独立初始化隐藏状态，输出原始时间坐标。
- **重叠语音边界。** 上游可通过 `overlap_intervals` 传入已知的多人同时说话区间，管线在采样点上扣除重叠后再按 `0.4–3.0s` 切窗。未提供重叠标注时，本原型不具备盲源分离能力。
- **双套声学特征解耦。** `TinyAudioCNN`（8 个残差块、672,922 参数、FP32 权重 2.736 MB）接收 64 维 Log-Mel；通过过滤后，系统回到原始 PCM 切片提取 80 维 Kaldi FBank（带 CMVN）送入冻结的预训练 `CAM++ ONNX`（3D-Speaker 中文 16 kHz 权重），两者特征完全隔离。
- **模板安全与鉴权。** API 支持 `Bearer` Token 认证（配置 `API_AUTH_TOKEN`，`APP_ENV=production` 时强制开启）；配置 `TEMPLATE_ENCRYPTION_KEY` 后，SQLite 中的声纹模板向量采用 `PBKDF2-HMAC-SHA256 + CTR/HMAC-SHA256` 认证加密落盘（`ENCv1:...`），并提供 `DELETE /api/v1/drivers/{driver_id}` 物理删除模板与关联复核记录。
- **复核说明与结论边界。** 复核工单说明默认使用离线模板适配器（`REVIEW_LLM_MODE=mock`），支持通过环境变量接入 OpenAI-compatible/vLLM 接口；录音级 `overall_decision` 仅汇总是否出现匹配片段，不代表整趟行程持续未换人。

## 快速启动（Docker Compose 与本机）

### 1. 准备预训练 ONNX 权重

运行权重准备脚本下载并按 SHA-256 校验 `Silero VAD v6.2.3` 与 `3D-Speaker CAM++` 中文 16 kHz ONNX 权重：

```powershell
python scripts/prepare_models.py --output-dir D:/workspace/driver-voice/models
```

### 2. 使用 Docker Compose 运行（已实测）

```powershell
$env:VOICE_MODEL_DIR = "D:/workspace/driver-voice/models"
$env:API_AUTH_TOKEN = "change-me-local-token"
$env:TEMPLATE_ENCRYPTION_KEY = "change-me-local-enc-key"
docker compose up -d --build
```

容器暴露 `http://127.0.0.1:8090`，模型目录只读挂载至 `/models`，默认加载仓库内校准阈值 `checkpoints/calibration_thresholds.json`（`THRESHOLD_MODE=calibrated`）。访问 `/readyz` 可核对 `vad_mode=silero_onnx`、`campp_mode=campp_onnx`、`thresholds_source=calibration_split_artifact`、`auth_enabled` 与 `template_encryption_enabled`。

### 3. 本机直接启动

```powershell
python -m pip install -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
# 按实际权重路径更新 .env 中的 VOICE_MODEL_DIR / SILERO_VAD_ONNX_PATH / CAMPP_ONNX_PATH
python -m uvicorn driver_voice_verify.api.app:app --app-dir src --host 127.0.0.1 --port 8090
```

调用示例（若设置了 `API_AUTH_TOKEN`，附带 `-H "Authorization: Bearer <token>"`）：

```powershell
curl.exe -sS -F "driver_id=DRV-DEMO" -F "files=@enroll.wav" http://127.0.0.1:8090/api/v1/drivers/enroll
curl.exe -sS -F "driver_id=DRV-DEMO" -F "file=@trip.wav" http://127.0.0.1:8090/api/v1/verify/recording
curl.exe -sS -X DELETE http://127.0.0.1:8090/api/v1/drivers/DRV-DEMO
```

## 实验一：公开真实语音数据集与全链路实测

因开源仓库不得包含真实网约车私有车内录音，本仓库提供可复现公开语音构建脚本 [`scripts/fetch_public_audio.py`](scripts/fetch_public_audio.py)：

- **自然对话（司机与乘客）**：从 HuggingFace 拉取公开开源中文多说话人语料 **`shenyunhang/AISHELL-1`（Apache-2.0）**，覆盖 **120 名真实说话人、3,814 条 16 kHz 真实人声 WAV**。
- **导航播报**：使用 **14 种 `edge-tts` 中文神经语音** 合成真实车载导航播报，并严格按数据集划分隔离音色（`train` 7 种、`val` 2 种、`cal` 2 种、`test` 3 种，零跨集音色重叠）。
- **去噪底捷径（同分布车厢噪声）**：两类语音统一叠加相同分布的 **6–18 dB** 车厢道路/发动机/空调复合背景噪声，避免模型依赖 SNR 捷径作弊。
- **防泄漏分组**：共构建 **5,973 个 3 秒片段**（`train=3,473` / `val=750` / `cal=750` / `test=1,000`），按说话人和原始录音严格分组，跨集重复说话人与重复录音均为 **0**；同时生成 **20 条 16 秒多事件交替发声混合行程录音** 与 **100 条独立测试集 3 秒 WAV**。

> 仓库受 GitHub 单文件 100 MB 限制，不包含 `data/features.npy`（113.9 MB）与 `data/sample_wavs/`，运行 `python scripts/fetch_public_audio.py` 即可完整重建，再执行 `scripts/train_models.py --filter-only` 与 `scripts/run_eval.py --require-pretrained --threshold-mode calibrated --save-calibration` 复现全部报告。

### 1. 导航播报过滤（TinyAudioCNN，8 残差块 / 672,922 参数 / 2.736 MB FP32）

仅对训练集做类别均衡采样与 `SpecAugment` 频谱增强，验证集选定最佳轮次与放行阈值 `0.65`；冻结后在 1,000 个未见说话人/未见导航音色测试片段上实测：

| 评测项（预切片测试集 `n=1,000`） | 命中 / 样本数 | 实测指标 |
| --- | ---: | ---: |
| 自然对话召回率（含司机 `91.52%` 与乘客 `100.0%`） | 585 / 614 | **95.28%** |
| 非目标导航播报过滤率 | 386 / 386 | **100.0%** |
| 放行片段自然对话精确率 | 585 / 585 | **100.0%** |
| 总体准确率 | 971 / 1,000 | **97.10%** |

### 2. 预训练 CAM++ ONNX 片段级声纹核验与校准集双阈值标定

每位司机首次录音中最多 4 段语音计算注册质心模板，整条注册录音退出探测池；同集其他司机及乘客计入异人对。在校准集（`cal`，8 名司机，208 同人对 / 3,376 异人对，含 1,920 乘客对）按目标 `FAR ≤ 1.2%`、`auto-FRR ≤ 1.0%` 且保留最小灰区宽度标定双阈值 **`[0.4169, 0.6369)`**，冻结后在独立测试集（`test`，9 名司机，306 同人对 / 4,896 异人对，含 2,448 乘客对）评测：

| 数据集 | 阈值策略 | 复核区间 | 单阈值 EER | 异人误通过（FAR@accept） | 自动误拒（FRR@reject） | 人工复核占比 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cal` | 固定参考 | `[0.38, 0.62)` | 1.037% | 85 / 3,376（2.518%） | 0 / 208（0.0%） | 60.407% |
| `cal` | **校准标定** | **`[0.4169, 0.6369)`** | **1.037%** | **40 / 3,376（1.185%）** | **0 / 208（0.0%）** | **50.167%** |
| `test` | 固定参考 | `[0.38, 0.62)` | 0.490% | 11 / 4,896（0.225%） | 0 / 306（0.0%） | 20.704% |
| `test` | **应用校准** | **`[0.4169, 0.6369)`** | **0.490%** | **2 / 4,896（0.041%）** | **0 / 306（0.0%）** | **14.591%** |

> 声纹分布（`test` 集）：同人平均余弦 `0.8360`，异人平均余弦 `0.2895`；在 `[0.4169, 0.6369)` 下测试集同人直接通过率达 `98.69%`（仅 4/306 进入人工复核，0 例自动误拒）。

### 3. 20 条真实多段交替发声行程端到端评测（含 Silero VAD 切分）

在 20 条由真实测试集司机语音、乘客语音、未见导航音色交替拼接的 16 秒车厢录音（共 80 个标注发声事件，含 40 段自然对话与 40 段导航播报）上使用校准阈值 `[0.4169, 0.6369)` 实测：

- **Silero VAD 事件检出率**：**98.75%（79 / 80）**，其中导航事件漏检 **0 / 40**（证实 Silero VAD 会同时检出导航播报与自然对话，必须经 `TinyAudioCNN` 二级过滤）
- **端到端自然对话召回率**：**92.50%（37 / 40）**
- **端到端导航播报过滤率**：**100.0%（40 / 40）**
- **行程级司机核验通过率**：**90.0%（18 / 20）**；**乘客段误通过率**：**0.0%（0 / 19）**

### 4. 单条 3 秒真实音频 CPU 端到端延迟

测试环境：Intel64 Family 6 Model 183（32 逻辑核），Windows，`PyTorch 2.16.0+cpu`（2 线程），`ONNX Runtime` 单线程，单并发，预热 5 次，计时范围包含解码 → Silero VAD → TinyAudioCNN → CAM++ 特征与向量提取 → 模板查询与余弦判定（不含 HTTP 与工单写入）：

| 样本集与解码路径 | 样本数（完成声纹比对） | P50 | P95（全部） | P95（完成比对） | P99（全部） |
| --- | --- | ---: | ---: | ---: | ---: |
| 公开测试集 3 秒 WAV · `PyAV`（进程内 FFmpeg C 库） | 100（79） | 125.03 ms | **153.61 ms** | **163.16 ms** | 180.61 ms |
| 公开测试集 3 秒 WAV · `ffmpeg_cli`（子进程对照） | 100（79） | 188.91 ms | **241.66 ms** | **243.32 ms** | 252.47 ms |
| 独立 3 秒系统读音对照 · `PyAV`（[`cpu-speech`](reports/cpu-speech/eval_report.md)） | 100（100） | 114.63 ms | **148.23 ms** | **148.23 ms** | 173.24 ms |

## 测试与代码质量

```powershell
$env:CAMPP_ONNX_PATH = "D:/workspace/driver-voice/models/campp.onnx"
$env:SILERO_VAD_ONNX_PATH = "D:/workspace/driver-voice/models/silero_vad.onnx"
python -m ruff check --no-cache src tests scripts
python -m pytest -q -p no:cacheprovider
```

关键源码索引：
- [公开真实语音数据抓取与构建](scripts/fetch_public_audio.py) · [数据分组与防泄漏校验](src/driver_voice_verify/data/splitter.py) · [重叠扣除与切窗](src/driver_voice_verify/audio/intervals.py)
- [Silero VAD ONNX 适配](src/driver_voice_verify/adapters/vad.py) · [CAM++ 80 维 FBank](src/driver_voice_verify/audio/campp_features.py) · [TinyAudioCNN](src/driver_voice_verify/models/tiny_audio_cnn.py)
- [校准集双阈值标定](src/driver_voice_verify/verification/calibrator.py) · [逐段核验流水线](src/driver_voice_verify/verification/pipeline.py) · [加密模板与工单存储](src/driver_voice_verify/verification/template_store.py) · [FastAPI 鉴权与限流](src/driver_voice_verify/api/app.py)

> 隐私与合规声明：声纹模板属于生物识别敏感信息。本仓库仅使用公开授权语料（`AISHELL-1` Apache-2.0 与 `edge-tts`）与演示存储；处理真实业务录音前应落实明示授权、密钥托管（KMS）、访问控制与定期清理机制。
