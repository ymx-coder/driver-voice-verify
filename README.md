# 网约车争议行程司机声纹核验与导航播报过滤原型

> **业务场景（对标滴滴出行等网约车人车一致性风控）**：当乘客反馈“接单司机与实际驾驶人不符”或上游风控触发异常单时，系统在充满**车载导航播报、乘客交谈与路噪/发动机/空调混叠**的车内短录音中，先毫秒级过滤导航播报、再对自然人声逐段声纹分诊，并将结构化线索写入**行程唯一复核单**，交由独立复核员发起人脸/身份补核或转交安全团队处理。

![系统读音样本的波形、两段VAD时间窗、过滤概率和声纹相似度](docs/architecture.svg)

[争议行程复核状态机](src/driver_voice_verify/verification/trip_review.py) · [Web 复核台](src/driver_voice_verify/api/static/index.html) · [逐段核验管线](src/driver_voice_verify/verification/pipeline.py) · [Docker 完整评测](reports/docker-onnx-20261231/eval_report.md) · [容器验收记录](reports/docker-onnx-20261231/http_checks.json) · [源文件哈希核验](reports/source-integrity/summary.json)

---

## 一、完整业务闭环：从乘客反馈到独立复核回执

车内单麦录音可能同时包含导航语音、司机与乘客对话。本原型没有驾驶席声源定位能力，无法仅靠单段录音归属确定驾驶席身份，因此将声纹定位为**争议行程线索分诊服务**，而不是自动封号器：

```mermaid
flowchart LR
    T["1. 业务触发<br/>乘客反馈人车不符 / 上游风控单<br/>POST /api/v1/trip-reviews"] --> P["2. 技术处理（抗车厢干扰）<br/>PyAV 解码 → Silero VAD → 扣除标注重叠<br/>TinyAudioCNN 过滤导航播报<br/>原始 PCM 80维 FBank → 预训练 CAM++<br/>校准双阈值分诊"]
    P --> O["3. 结果输出（每趟行程唯一建单）<br/>线索信号: match_present / inconclusive /<br/>no_match_observed / insufficient_audio / no_audio<br/>含导航过滤统计与推荐动作<br/>不存原始录音与声纹向量"]
    O --> R["4. 业务方怎么用（独立复核员队列）<br/>GET /api/v1/trip-reviews"]
    R -->|线索不足/灰区| A["发起人脸或身份补核<br/>(awaiting_recheck)"]
    R -->|已有独立核验通过回执| V["结案 verified<br/>不改写模板与账号状态"]
    A -->|收到补核通过回执| V
    R -->|确认需上游介入| F["附独立依据+受理单号<br/>转交安全团队 (referred)"]
    A -->|补核异常转交| F
```

- **单趟行程唯一复核单**：同一 `trip_id` 重复建单返回 `409`，不按每个说话人重复派单。无授权录音时仍可登记为 `no_audio` 进入补核队列。
- **业务防误伤红线**：乘客发言不匹配只记为线索，**绝不累计为司机违规次数**；核验与复核流转**严禁自动改写司机注册模板**，亦不直接改变账号或派单资格。
- **防走过场闭环校验**：上游风控（`API_AUTH_TOKEN`）与复核员（`REVIEWER_API_TOKEN`）双凭据物理隔离；复核员提交动作时校验独立核验单号与受理单号**不可复用原投诉单号或音频编号**（冲突返回 `409`）。

---

## 二、技术选型与网约车载客真实干扰强绑定

| 网约车载客真实痛点 | 对应技术选型 | 代码落地 |
| --- | --- | --- |
| **Silero VAD 会同时把车机导航播报检出，直接比对会导致海量误拒涌入审核队列** | 前置轻量 `TinyAudioCNN`（8 残差块、672,922 参数、FP32 2.736 MB，64 维 Log-Mel）在声纹推理前过滤非目标导航，仅放行自然对话 | [tiny_audio_cnn.py](src/driver_voice_verify/models/tiny_audio_cnn.py) · [pipeline.py](src/driver_voice_verify/verification/pipeline.py) |
| **短片段循环补齐会引入频谱伪影，拉低同人余弦相似度** | **双套声学特征物理隔离**：过滤器用 64 维 Log-Mel；通过后退回原始 PCM 切片重新提取 80 维 Kaldi FBank（带 CMVN）送入冻结预训练 `CAM++ ONNX`（192 维） | [features.py](src/driver_voice_verify/audio/features.py) · [campp_features.py](src/driver_voice_verify/audio/campp_features.py) |
| **同订单切片跨训练/测试集会泄露路噪背景，不同信噪比会制造分类捷径** | 按说话人 + 原始录音严格分组切分（4,049 个源文件 SHA-256 跨集重复为 0），所有类别统一叠加同分布 **6–18 dB** 车厢噪声；仅对训练集做均衡采样与 `SpecAugment` | [splitter.py](src/driver_voice_verify/data/splitter.py) · [fetch_public_audio.py](scripts/fetch_public_audio.py) · [verify_public_sources.py](scripts/verify_public_sources.py) |
| **单阈值无法同时压低“放过替驾 (FAR)”与“误伤真司机 (FRR)”** | 独立 `cal` 校准集按 `FAR ≤ 1.2%`、`auto-FRR ≤ 1.0%` 标定双阈值 `[0.4169, 0.6369)` 并绑定编码器 ID 持久化，测试集全程冻结；中间灰区导流人工复核 | [calibrator.py](src/driver_voice_verify/verification/calibrator.py) · [calibration_thresholds.json](checkpoints/calibration_thresholds.json) |
| **批量短音频推理中反复起 `ffmpeg` 子进程拖垮 CPU P95 延迟** | 默认采用 `PyAV` 进程内调用 FFmpeg C 库（`libavformat`/`libavcodec`/`libswresample`），Docker Linux 3 秒音频 P95 较 CLI 子进程下降约 33% | [ffmpeg_decoder.py](src/driver_voice_verify/audio/ffmpeg_decoder.py) |
| **声纹向量属于敏感生物特征，须支持加密存储与注销而不销毁历史工单** | `PBKDF2 + CTR/HMAC-SHA256` 认证加密存储模板（`ENCv1:...`），`DELETE /api/v1/drivers/{driver_id}` 物理删除模板同时保留不含原音与向量的脱敏复核单 | [template_store.py](src/driver_voice_verify/verification/template_store.py) · [trip_review.py](src/driver_voice_verify/verification/trip_review.py) |

---

## 三、公开语料与真实 ONNX 全链路实测（Docker Linux 权威批次）

> 完整实测报告：[docker-onnx-20261231/eval_report.md](reports/docker-onnx-20261231/eval_report.md) · [metrics.json](reports/docker-onnx-20261231/metrics.json) · [容器接口验收](reports/docker-onnx-20261231/http_checks.json) · [源文件完整性汇总](reports/source-integrity/summary.json)

因开源仓库不得包含真实网约车私有订单录音，本仓库通过 [fetch_public_audio.py](scripts/fetch_public_audio.py) 构造可完全复现的公开语音基准：
- **自然对话**：`AISHELL-1`（Apache-2.0）120 名真实中文说话人、3,814 段普通话朗读语音，分配模拟司机与乘客角色。
- **导航播报**：14 种中文神经 TTS 音色（按 `train/val/cal/test = 7/2/2/3` 严格隔离音色）生成 2,159 段播报；两类语音统一叠加同分布 6–18 dB 车厢路噪/发动机/空调声。
- **防泄漏校验**：5,973 段按说话人和录音分组（`train=3,473` / `val=750` / `cal=750` / `test=1,000`），跨集说话人、录音及 **4,049 个唯一源文件 SHA-256 指纹重复均为 0**。

### 1. 导航播报过滤（`TinyAudioCNN`，8 残差块 / 672,922 参数 / 2.736 MB FP32，验证集阈值 `0.65`）

| 预切片测试集指标（`n = 1,000`） | 正确判定 / 分母 | 实测结果 |
| --- | ---: | ---: |
| 自然对话召回率（含司机 `91.52%` 与乘客 `100.0%`） | 585 / 614 | **95.28%** |
| 非目标导航播报过滤率 | 386 / 386 | **100.0%** |
| 放行片段中自然对话占比（精确率） | 585 / 585 | **100.0%** |

### 2. 预训练 `CAM++ ONNX` 片段级声纹核验与双阈值校准

每位模拟司机仅以首个录音分组中至多 4 段语音计算注册质心并整组退出探测池，同集乘客及其他司机计入异人对：

| 数据集 | 阈值来源 | 复核区间 | 单阈值 EER | 异人误通过（FAR@accept） | 自动误拒（FRR@reject） | 人工复核占比 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `cal`（208 同 / 3,376 异） | 固定参考 | `[0.38, 0.62)` | 1.037% | 85 / 3,376（2.518%） | 0 / 208（0.0%） | 60.407% |
| `cal`（208 同 / 3,376 异） | **校准标定** | **`[0.4169, 0.6369)`** | **1.037%** | **40 / 3,376（1.185%）** | **0 / 208（0.0%）** | **50.167%** |
| `test`（306 同 / 4,896 异） | 固定参考 | `[0.38, 0.62)` | 0.490% | 11 / 4,896（0.225%） | 0 / 306（0.0%） | 20.704% |
| `test`（306 同 / 4,896 异） | **应用校准** | **`[0.4169, 0.6369)`** | **0.490%** | **2 / 4,896（0.041%）** | **0 / 306（0.0%）** | **14.591%** |

### 3. 20 条多段交替发声模拟行程端到端实测（含 `Silero VAD`）

每条 16 秒录音含司机、乘客及两段未见音色导航（共 80 个标注发声事件，Docker 固定 `[0.38, 0.62)` 回放，Windows 校准 `[0.4169, 0.6369)` 复跑结果一致）：
- **`Silero VAD` 事件检出率**：**`98.75%`（79 / 80）**，**0 / 40 导航漏检**（实证导航必然穿透 VAD，必须前置过滤）。
- **端到端过滤与身份归因**：自然对话放行 **`92.5%`（37 / 40）**，导航拦截 **`100.0%`（40 / 40）**；20 段司机语音中 **18 段匹配（`90.0%`）**、2 段被过滤器误拦、自动误拒 **`0.0%`**；20 次乘客事件中 19 次进入比对，**乘客误匹配 `0 / 19`（`0.0%`）**，不存在“靠乘客误匹配冒充司机命中”的伪阳性行程。

### 4. 单条 3 秒真实 WAV 的 Docker Linux CPU 端到端耗时

测试环境：Intel Core i9-14900HX，Linux 容器 CPU，`PyTorch 2.16.0+cpu`（2 线程），`ONNX Runtime` 单线程，单并发，预热 5 次（计时涵盖解码 → VAD → 过滤 → 按需 CAM++ 声纹比对，不含 HTTP 与工单落库）：

| 解码路径 | 全部 100 条 P50 | 全部 100 条 P95 | 完成声纹比对 79 条 P95 |
| --- | ---: | ---: | ---: |
| **`PyAV`（进程内 FFmpeg C 库，默认）** | 145.33 ms | **169.98 ms** | **171.13 ms** |
| `ffmpeg_cli`（命令行子进程对照） | 234.85 ms | 254.89 ms | 255.18 ms |

> 历史对照报告保留于 [早期 Windows 公开语音评测](reports/public-audio-onnx-eval/eval_report.md) 与 [独立 100 条桌面读音计时](reports/cpu-speech/eval_report.md)（P95 `148.23 ms`），请勿跨环境混拼数字。

---

## 四、工程权衡与诚实局限（STAR-L · Learning & Limitation）

1. **为什么把声纹严格限定为“复核分诊线索”而非自动封号？**  
   单通道车内音频无法判断说话人坐在主驾还是后排；一趟行程全程只有乘客说话时，所有片段都不匹配注册司机，绝不能自动累计违规。因此状态机只输出 `no_match_observed` / `inconclusive` 等客观线索，必须由复核员结合人脸/身份补核回执结案。
2. **公开模拟语料与真实网约车厢的分布差距**  
   当前 `100%` 导航过滤率（测试集 386 段播报来自 51 条底音）和 `0.49%` EER 仅代表当前公开朗读 + 合成导航 + 模拟噪声基准上的结果，**不能直接外推到真实网约车订单**。真实场景中的方言口音、强烈情绪、开窗风噪、车机压缩失真与真实导航回声会显著抬高 EER，上线前需使用授权真实车厢数据重训过滤模型并在新校准集重新拟合双阈值。
3. **重叠语音边界**  
   系统支持在采样点上精确扣除上游标注的多人重叠区间（`overlap_intervals`），但未集成盲源说话人分离；当司机与乘客同时开口且无上游重叠标注时，比对质量会下降。

---

## 五、快速启动、容器复跑与测试

### 1. 准备预训练 ONNX 权重与启动 Docker Compose

以下 PowerShell 命令均在仓库根目录执行，不依赖固定盘符或目录。批评测覆盖文件需要 Docker Compose v2.24+。当前 Compose 会将未设置的 FILTER_THRESHOLD 传成空字符串，而 Settings 不接受空值；启动服务或批评测前，使用对应训练摘要中的已核验配置。

```powershell
python scripts/prepare_models.py --output-dir ./models

$env:VOICE_MODEL_DIR = (Resolve-Path ./models).Path
# 使用仓库已有且已核验的训练摘要设置播报过滤器配置，不自行填写估计值。
$filterConfig = Get-Content ./checkpoints/train_summary.json -Raw | ConvertFrom-Json
if ($null -eq $filterConfig.tiny_audio_cnn.val_tuned_filter_threshold) {
    throw "缺少已核验的播报过滤器配置，请先提供对应训练摘要"
}
$env:FILTER_THRESHOLD = $filterConfig.tiny_audio_cnn.val_tuned_filter_threshold.ToString([Globalization.CultureInfo]::InvariantCulture)
$env:API_AUTH_TOKEN = python -c "import secrets; print(secrets.token_hex(32))"
$env:REVIEWER_API_TOKEN = python -c "import secrets; print(secrets.token_hex(32))"
$env:REVIEWER_ID = "reviewer-local-1"
$env:TEMPLATE_ENCRYPTION_KEY = python -c "import secrets; print(secrets.token_hex(32))"
docker compose up -d --build --wait
```

启动后可访问：
- **争议行程声纹线索 Web 复核台**：`http://127.0.0.1:8090/`
- **OpenAPI / 就绪探针**：`http://127.0.0.1:8090/docs` · `/readyz`（默认加载校准阈值 `checkpoints/calibration_thresholds.json`）

先按下节完成公开语料构建、确认公开片段缓存与 data 目录中的评测文件已生成，再执行全链路容器接口验收（建单、双 Token 隔离 `403`、复用回执 `409`、补核/转交、全重叠 `insufficient_audio`、模板加密与注销）：

```powershell
$env:VOICE_CLIP_DIR = Join-Path $HOME ".cache/driver-voice-verify/public_audio_clips"
python checks/docker_flow.py
```

### 2. 复现公开语料构建、Docker 批评测与本地全量测试

> 依赖说明：运行 `scripts/fetch_public_audio.py` 生成导航神经语音需安装可选依赖 `public-data`（`pip install -e ".[dev,public-data]"`）。  
> 跨平台默认缓存根目录为 `~/.cache/driver-voice-verify/`（Linux/macOS 为 `$HOME/.cache/driver-voice-verify`，Windows 为 `%USERPROFILE%\.cache\driver-voice-verify`），亦可通过 `--raw-root` 与 `--clips-root` 自定义路径。
> 音频缓存、生成的特征矩阵（如 `data/features.npy`）、额外下载的模型及真实录音均留在本地，不上传 Git；本地凭据和 `.env` 也不提交。

```powershell
# 安装含公开语料抓取依赖的开发环境
pip install -e ".[dev,public-data]"

# 重建 5,973 段公开真实语音特征集（受 GitHub 100 MB 限制，仓库不含 data/features.npy）
# 默认缓存路径：~/.cache/driver-voice-verify/public_audio_raw 与 ~/.cache/driver-voice-verify/public_audio_clips
python scripts/fetch_public_audio.py

# 离线重放并核验全部 4,049 个唯一源文件 SHA-256 指纹（必须指定新的空 --output-dir）
$cacheRoot = Join-Path $HOME ".cache/driver-voice-verify"
python scripts/verify_public_sources.py `
  --raw-root (Join-Path $cacheRoot "public_audio_raw") `
  --clips-root (Join-Path $cacheRoot "public_audio_clips") `
  --output-dir ("reports/source-check-" + (Get-Date -Format yyyyMMdd-HHmmss))

# Linux / macOS 示例：
# python scripts/verify_public_sources.py \
#   --raw-root "$HOME/.cache/driver-voice-verify/public_audio_raw" \
#   --clips-root "$HOME/.cache/driver-voice-verify/public_audio_clips" \
#   --output-dir "reports/source-check-$(date -u +%Y%m%dT%H%M%SZ)"

# Docker 批评测：先完成上述公开语料构建；运行阶段离线，镜像构建可能联网
$env:VOICE_MODEL_DIR = (Resolve-Path ./models).Path
# 使用仓库已有且已核验的训练摘要设置播报过滤器配置，不自行填写估计值。
$filterConfig = Get-Content ./checkpoints/train_summary.json -Raw | ConvertFrom-Json
if ($null -eq $filterConfig.tiny_audio_cnn.val_tuned_filter_threshold) {
    throw "缺少已核验的播报过滤器配置，请先提供对应训练摘要"
}
$env:FILTER_THRESHOLD = $filterConfig.tiny_audio_cnn.val_tuned_filter_threshold.ToString([Globalization.CultureInfo]::InvariantCulture)
$env:VOICE_CLIP_DIR = Join-Path $HOME ".cache/driver-voice-verify/public_audio_clips"
$env:THRESHOLD_MODE = "calibrated" # 显式选择本次评测模式，覆盖旧环境变量
if (-not (Test-Path ./data/features.npy -PathType Leaf)) {
    throw "请先完成公开语料构建，生成 data/features.npy"
}
$env:VOICE_EVAL_DIR = (New-Item -ItemType Directory -Path ("reports/run-" + (Get-Date -Format yyyyMMdd-HHmmss))).FullName
docker compose -f docker-compose.yml -f docker-compose.eval.yml run --build --no-deps --rm -T voice-verify-api

# ./data、模型和公开片段缓存以只读方式挂载；VOICE_EVAL_DIR 应为空且容器可写。
# 本命令不会更新挂载的历史评测报告或模型文件。

# 本机静态检查与全量测试
$env:CAMPP_ONNX_PATH = (Resolve-Path ./models/campp.onnx).Path
$env:SILERO_VAD_ONNX_PATH = (Resolve-Path ./models/silero_vad.onnx).Path
ruff check --no-cache src tests scripts checks
pytest -q -p no:cacheprovider
```

仓库 CI 仅做 Python 语法编译及普通配置、模拟报告发布测试，不下载模型或音频，不代表完整模型集成与准确率验收。

| 关注模块 | 源码入口 |
| --- | --- |
| 争议行程复核状态机与 Web 复核台 | [trip_review.py](src/driver_voice_verify/verification/trip_review.py) · [app.py](src/driver_voice_verify/api/app.py) · [index.html](src/driver_voice_verify/api/static/index.html) |
| 公开语料抓取、防泄漏分组与哈希复核 | [fetch_public_audio.py](scripts/fetch_public_audio.py) · [splitter.py](src/driver_voice_verify/data/splitter.py) · [verify_public_sources.py](scripts/verify_public_sources.py) |
| 解码、重叠切窗、VAD 与双特征提取 | [ffmpeg_decoder.py](src/driver_voice_verify/audio/ffmpeg_decoder.py) · [intervals.py](src/driver_voice_verify/audio/intervals.py) · [vad.py](src/driver_voice_verify/adapters/vad.py) · [campp_features.py](src/driver_voice_verify/audio/campp_features.py) |
| 播报过滤、校准标定与加密模板库 | [tiny_audio_cnn.py](src/driver_voice_verify/models/tiny_audio_cnn.py) · [calibrator.py](src/driver_voice_verify/verification/calibrator.py) · [template_store.py](src/driver_voice_verify/verification/template_store.py) |

## 许可证

本仓原创代码采用 MIT 许可证（见 LICENSE）。第三方模型、数据集及依赖仍遵循各自的许可证；本地真实 WAV、生成特征、额外模型文件和凭据不随仓库发布。
