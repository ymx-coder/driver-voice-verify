# 网约车司机声纹核验与导航播报过滤原型

面向网约车司乘身份争议复核场景的声纹核验与导航播报过滤原型（Python + FastAPI + PyTorch + ONNX Runtime + SQLite / MySQL / Redis / RabbitMQ + Docker）：对混有导航播报与乘客语音的车厢录音执行 Silero VAD 分段、TinyAudioCNN 播报过滤和 CAM++ 192 维声纹比对，并提供基于 MySQL 事务 Outbox、Redis 加密缓存与 RabbitMQ 手动确认/死信队列的异步核验流水线；最终身份结论由人工复核结合独立证据作出。

[120 段混合录音实测](reports/mixed-trips-120/README.md) | [异步核验架构](docs/async-verification.md) | [异步吞吐与故障恢复](reports/async-recordings/README.md) | [快速开始](#快速开始) | [评测与结果](#评测与结果) | [常见问题](#faq)

## 异步核验服务（MySQL + Redis + RabbitMQ 真实现）

需要先受理、稍后查结果时，使用[异步核验接口](docs/async-verification.md)与独立部署编排 [compose.async.yml](compose.async.yml)。FastAPI 将任务和 Outbox 事件写入同一 MySQL InnoDB 事务（[store.py](src/driver_voice_verify/jobs/store.py)）；Outbox Relay 通过 `FOR UPDATE SKIP LOCKED` 与 RabbitMQ 发布确认分发任务（[runner.py](src/driver_voice_verify/jobs/runner.py)）；Worker 持有 MySQL 会话锁执行核验，提交结果并写通 Redis AES-GCM 加密缓存（[cache.py](src/driver_voice_verify/jobs/cache.py)）后再手动 ACK，重试 3 次耗尽转入死信队列 `voice.verify.dead`。真实 MySQL + Redis + RabbitMQ 集成测试已接入 [GitHub Actions CI](.github/workflows/ordinary-smoke.yml)（[test_async_middleware_integration.py](tests/test_async_middleware_integration.py)）。原有同步接口、工单复核和 SQLite 模板库继续可用。

```text
上传录音 -> 任务与Outbox一起提交 -> 返回202
                    |
                    v
            消息发布确认 -> RabbitMQ -> Worker逐段核验
                                         |
                 查询结果 <- Redis/MySQL <-- 完成后写通缓存并ACK
                                         +-- 失败重试或转入死信队列
```

单机 Docker、双 Worker、8 个并发客户端，每轮处理 100 段 3 秒录音。在标准 PCM 直接读取、CAM++ 线程调优基础上，叠加 Silero 零拷贝双缓冲 IOBinding、TinyAudioCNN Conv+BN 融合 `channels_last`、MySQL 温连接池与提交后写通 Redis 缓存后，端到端吞吐中位数从 **14.83 升至 19.47 段/秒**（推理路径 P95 由 **130.89 降至 92.76 毫秒**），40 轮 4,000 段次逐窗口决策摘要完全一致。详见[40 轮实测与故障恢复记录](reports/async-recordings/README.md)。

## 背景与约束

[东莞市应急管理局公开材料第5页](https://dgsafety.dg.gov.cn/attachment/0/377/377626/4474628.pdf#page=5)记录了滴滴结合人脸、声纹、行为和乘客反馈核对实际驾驶员身份的做法。本项目取其中的录音辅助复核场景。平台实际采用的模型、阈值和中间件未公开核实。[Zalando的异步事件发布实践](https://engineering.zalando.com/posts/2022/02/transactional-outbox-with-aws-lambda-and-dynamodb.html)说明了如何处理业务写入与消息发布之间的故障窗口。这里选用MySQL和RabbitMQ实现这一流程。

乘客反馈“来接我的人和平台照片不一样”。上游系统发来行程号、登记司机编号和一段经授权的车内录音。录音里有导航播报、乘客问路、司机应答。整段提取一个声纹，复核员很难知道结果对应谁说的哪句话。

以仓库里的`TRIP-01`为例，16秒里有四次交替发声。语音检测把其中一次导航分成两段，最后得到五个窗口。只看窗口数量会误以为有五个人发言。页面因此保留每段的起止时间和处理结果，复核员可以回到对应录音位置核实。

还有一类行程只有投诉记录，没有可用录音。系统允许先登记争议，后续走身份补核或转交。这样值班人员能从同一个队列接手录音缺失和需要进一步核实的案件。

## 目标与非目标

项目处理上游已经标记的争议行程。接入前需要确认谁提供录音、谁维护注册模板、谁能出具独立核验回执。

| 环节 | 本项目处理 | 需要其他系统或人员完成 |
| --- | --- | --- |
| 受理 | 按行程号建单，记录反馈或身份预警编号 | 上游识别争议并核实录音使用范围 |
| 音频分析 | 定位语音、跳过已标记的重叠区间、过滤播报 | 提供重叠标注、原录音和受控回听入口 |
| 声纹比对 | 将可用片段与指定司机的注册模板逐一比较 | 确认注册人身份和录音质量 |
| 人工处理 | 登记补核、核验结果或转交回执 | 人工判断驾驶人身份，按业务制度处理争议 |

声纹相似只能说明声音与已登记的样本接近。音频本身没有座位信息。系统不据此自动判罚，也不把乘客说话造成的不匹配累计为违规。

## 架构总览

FastAPI接收上传和复核请求。音频计算通过受并发限制的工作线程执行，SQLite保存注册模板、行程记录和复核历史。默认推理使用本地模型，行程状态由明确的业务规则推进。

| 模块 | 输入和输出 | 实现 |
| --- | --- | --- |
| 请求入口 | 分开验证业务系统和复核员凭据，校验表单与版本 | [API](src/driver_voice_verify/api/app.py) |
| 解码与分段 | 用PyAV解码音频，Silero VAD检测有人说话的时间区间 | [解码器](src/driver_voice_verify/audio/ffmpeg_decoder.py)和[区间处理](src/driver_voice_verify/audio/intervals.py) |
| 播报过滤 | TinyAudioCNN根据声音的时频特征估算自然对话概率 | [分类模型](src/driver_voice_verify/models/tiny_audio_cnn.py) |
| 说话人核验 | CAM++把语音编码为192维向量，与指定模板计算相似度 | [声纹适配器](src/driver_voice_verify/adapters/camplusplus.py) |
| 行程汇总 | 合并片段线索，检查回执编号和工单版本 | [行程复核](src/driver_voice_verify/verification/trip_review.py) |
| 模板与片段工单 | 管理模板版本、编码器标识和需人工查看的单段记录 | [存储层](src/driver_voice_verify/verification/template_store.py) |

各模块的计数单位不同。语音检测输出时间窗口，声纹模块输出完成比对的片段，业务层最终只给一趟行程建一张单。排查异常时要从行程号回到片段，再回到原始录音。

## 核心流程

下面沿着一张复核单看四个环节。接入方提供行程和录音，服务生成逐段线索，复核员核实补充材料，处理历史保留每次提交的版本和凭据编号。

### 请求怎样进入复核队列

业务系统负责创建请求，复核员负责处理结果。接口先检查身份和表单。录音缺失会影响能提供的线索，凭据错误则会直接终止本次访问。

```text
业务系统 POST /api/v1/trip-reviews
  |
  +-- 身份或表单无效 --> 返回错误，停止处理
  |
  +-- 行程已存在
  |     +-- 关键字段一致 --> 返回原单
  |     +-- 关键字段冲突 --> HTTP 409
  |
  +-- 没有录音 --------> no_audio
  |
  +-- 有录音 ----------> 读取注册模板，逐段分析
                              |
                              v
                     保存待复核记录 pending
                              |
复核员凭据 --> 读取队列 ------+
  |
  +-- 无权复核 --> 中止本次请求
  |
  +-- 有权复核 --> 申请补核、登记核验结果或转交
```

无录音的行程也以`pending`进入队列。`signal`表示录音提供的线索，`state`表示人处理到哪一步。已有匹配片段的单仍在待办中，直到复核员提交有效回执。

### 一段录音怎样产生证据

注册阶段使用已确认身份的语音建立模板。核验阶段只读取请求指定司机的模板。下面的两条输入在比对时汇合，便于区分模板问题和待检录音问题。

```text
授权录音 --> 解码为16 kHz单声道 --> 检出语音区间
                                          |
                      上游重叠区间 ------> 扣除重叠、切分窗口
                                          |
                                          v
                              自然对话概率达到0.65？
                                 |               |
                                否              是
                                 |               |
                           记录过滤结果       CAM++提取向量
                                                 |
司机编号 --> 注册模板、版本与编码器标识 ---------+
                                                 v
                                  余弦相似度与双阈值判定
                                                 |
                                    时间范围、判定、行程线索
```

余弦相似度衡量两个向量方向的接近程度。默认声纹阈值来自[校准记录](checkpoints/calibration_thresholds.json)。相似度低于0.4169记为该段不匹配，达到0.6369记为匹配，中间区间由人查看。前面的0.65用来筛选自然对话，和声纹相似度属于两个不同的分数。

### 怎样读一趟行程的结果

复核`TRIP-01`时，先对照[录音标注](data/sample_wavs_manifest.json)和[本次接口返回](reports/voice-19d1dc8/docker-flow.json)。下面的时间以录音开头为零点，单位为秒。

```text
 0.640 至  3.072    匹配登记模板
 4.416 至  5.792    播报过滤
 5.952 至  6.816    播报过滤
 8.000 至 10.400    与模板不匹配
11.776 至 14.240    播报过滤
          |
          v
5个窗口 --> 过滤3个 --> 实际比对2个 --> 至少1个匹配
                                              |
                                      match_present
```

本例中司机开口后乘客也说了话，两个比对结果可以同时成立。若把整段标记为多人重叠，系统返回`inconclusive`和一条人工复核提示。该提示用于解释证据不足，实际比对次数为零。

### 复核员如何结案

队列中有些行程需要补充材料，有些已经有独立核验结果。下面列出允许的业务去向。每次操作都要带上当前版本号和新的依据编号。

```text
待复核 pending
  +-- request_recheck --> 等待补核 awaiting_recheck
  |                              |
  |                       收到独立核验结果
  |                              |
  +------------------------------+
                 |
                 +-- verify --> 核验通过 verified
                 |
                 +-- refer  --> 已转交 referred
```

例如，第一次提交的是补核申请号，第二次登记的应是身份核验结果号。转交时还要提供接收方的受理单号。把原投诉编号再填一次会失去独立证据的意义，接口会拒绝复用。

## 关键设计决策

这些选择影响复核工作量和接入成本。试用时可以用同一条混合录音改变一个条件，观察返回值如何变化。

| 问题 | 方案 | 权衡 | 结果 |
| --- | --- | --- | --- |
| 录音里有多个人说话 | 逐段比对，保留时间位置 | 短句可用信息较少 | 同一单能同时看到匹配与不匹配 |
| 导航也会被识别为语音 | 在声纹提取前加播报分类器 | 错过滤的自然语音无法进入比对 | 模拟录音中2次司机发声在此被拦下 |
| 两个人同时说话 | 扣除上游标出的重叠区间 | 需要上游提供时间标注 | 全程重叠时转人工，实际比对为零 |
| 单一阈值会强行二选一 | 设置接受和拒绝两个阈值 | 中间区间增加人工查看量 | 校准阈值下14.591%的测试样本对落在中间区间 |
| 上传超时引发重复建单 | 同一行程核对司机、触发来源和凭据编号 | 重新分析需要单独的业务流程 | 相同请求返回原单，变更关联编号返回409 |
| 车内录音可能来自乘客 | 核验过程固定模板版本 | 更新模板需另行注册 | 复核结束后模板版本保持不变 |

播报过滤和声纹判定需要分开调。若司机发言根本没进入比对，降低声纹接受阈值不会找回这段声音。应先看语音区间和过滤结果，再决定要调哪个环节。

## 评测与结果

评测使用 AISHELL-1 朗读语音模拟司机和乘客，用 14 种按划分隔离的中文神经语音模拟导航。5,973 个三秒片段按说话人和录音分组，训练、验证、校准和测试分别为 3,473、750、750 和 1,000 段（跨集说话人与录音泄漏均为 0）。

全部对外指标对应独立脚本与逐单 JSON 账本，可零权重复核：`python checks/verify_mixed_trips.py` 与 `python checks/verify_driver_metrics.py`。

| 指标 | 样本与口径 | 对比基线 | 实测结果 | 脚本与账本出处 |
| --- | --- | --- | --- | --- |
| 自然对话召回率 | 1,000 预切片中的 614 段自然语音（含乘客） | 不过滤全部放行 | **585/614（95.28%）** | `scripts/run_eval.py` · [metrics.json](reports/voice-19d1dc8/metrics.json) |
| 导航过滤率 | 386 段导航（51 份独立底音） | 不过滤拦截 0 段 | **386/386（100.0%）** | `scripts/run_eval.py` · [summary.json](reports/source-integrity/summary.json) |
| 片段级 EER（唯一口径） | 测试集 5,202 对已标注自然语音（306 同人 / 4,896 异人），ROC FAR/FRR 插值交点 | — | **0.49%** | `scripts/run_eval.py` → `calibrator.py::compute_eer` · [metrics.json](reports/voice-19d1dc8/metrics.json) |
| 异人误通过 / 同人直接通过 | 同上 5,202 对，冻结校准双阈值 `[0.4169, 0.6369)` | 固定 `[0.38, 0.62)` 误通过 11/4,896 | **2/4,896（0.041%）/ 302/306**（自动误拒 0/306，复核占比 14.591%） | `scripts/run_eval.py` · [metrics.json](reports/voice-19d1dc8/metrics.json) |
| **120 段混合录音端到端实测** | **100 正例行程**（100 条不重复测试司机探测段）+ **20 冒充负例行程**（无目标司机），校准阈值 `[0.4169, 0.6369)` | 早期 20 段固定阈值 18/20 | 正例命中目标司机 **89/100（89.0%）**；冒充负例误匹配 **0/20（0.0%）**；480 事件 VAD 检出 **480/480**、导航拦截 **240/240** | `scripts/eval_mixed_trips.py` · [120 段账本](reports/mixed-trips-120/README.md) |
| 单段 16 秒混合行程 CPU 耗时 | 上述 120 段 16 秒行程，2 线程 PyTorch + 2 线程 CAM++ | 优化前 228.8 ms/行程 | **P50 200.64 ms / P95 219.18 ms**（均 199.1 ms） | `scripts/eval_mixed_trips.py` · [metrics.json](reports/mixed-trips-120/metrics.json) |
| 异步端到端吞吐（MySQL+Redis+MQ） | Docker 双 Worker、8 并发客户端、100 段 3 秒录音 | 原始解码 14.83 段/秒（P95 130.89 ms） | **19.47 段/秒**（推理路径 P95 **92.76 ms**） | `checks/async_recordings.py` · [async-recordings](reports/async-recordings/README.md) |

> **唯一 EER 口径说明**：本仓库对外仅采用上述**测试集真值自然语音样本对单阈值 EER（`0.49%`，`scripts/run_eval.py` → `evaluation/segments.py::calibrate_and_eval_speaker_verification` → `verification/calibrator.py::compute_eer`，账本为 `reports/voice-19d1dc8/metrics.json` 的 `test_speaker_verification.eer_pct`）**。校准集仅用于冻结双阈值 `[0.4169, 0.6369)`，不作为并列 EER 指标宣传；`checkpoints/train_summary.json` 中的 `campp_local_encoder` 仅为旧离线回退编码器训练记录，生产 ONNX 路径不使用。

样本对测试直接使用标注为自然语音的片段，含 9 位测试司机，多次配对共用 `S01` 注册模板。先经过播报过滤再统计时，异人对剩 4,696 个、误通过 2 对，同人对剩 281 个。120 段端到端混合录音的 11 条未自动命中正例中，10 条在播报过滤阶段被误滤、1 条落入人工复核区间、0 条被自动误拒、0 条被 VAD 漏检。模拟录音结果不能直接换算为真实网约车线上核验通过率。

### 复测时怎样定位漏检

一次漏检可能来自录音切分、播报过滤或声纹比对。按处理顺序找第一个丢失目标语音的位置，才能知道要改模型、阈值还是标注。

```text
固定语料清单与划分 --> 运行基线 --> 逐条对照发声时间和身份标注
                                         |
             +---------------------------+------------------+
             |                           |                  |
        未检出语音                   被误当作播报        比对落在错误区间
             |                           |                  |
        核对切分边界                 查看过滤得分        核对模板和采集条件
             |                           |                  |
             +-----------> 在开发数据上调整相关模块 <-------+
                                  |
                    校准阈值并冻结 --> 测试集复测
```

例如，本次有2个司机发声事件在过滤阶段丢失。复测时应同时观察自然语音放行量与导航残留。若反复用这两条测试录音调整参数，后续需要另取独立录音评估泛化能力。

## 快速开始

在仓库根目录使用Python 3.12、PowerShell 7和Docker Compose。首次准备模型需要联网。下载脚本会核对文件摘要，容器构建时安装服务依赖。模型就绪后，缺录音的演示无需下载整套语料。ONNX是这两个预训练模型的文件格式，模型由ONNX Runtime在本地运行。

```powershell
python scripts/prepare_models.py --output-dir ./models
python scripts/prepare_models.py --output-dir ./models --check-only
```

在本机`.env`配置下面的变量。三个占位符分别换为独立随机值。模板密钥要随数据库一起妥善保管，重新启动时沿用原值。仓库提供的播报过滤阈值见[训练记录](checkpoints/train_summary.json)。

```dotenv
VOICE_MODEL_DIR=./models
FILTER_THRESHOLD=0.65
THRESHOLD_MODE=calibrated
API_AUTH_TOKEN=<业务系统令牌>
REVIEWER_API_TOKEN=<独立复核员令牌>
TEMPLATE_ENCRYPTION_KEY=<本地保存的模板密钥>
```

```powershell
docker compose config --quiet
docker compose up -d --build --wait
Invoke-RestMethod http://127.0.0.1:8090/healthz
Invoke-RestMethod http://127.0.0.1:8090/readyz
```

检查`ready`、`filter_weights_loaded`和`template_encryption_enabled`。模型模式应为`silero_onnx`和`campp_onnx`。打开[复核台](http://127.0.0.1:8090/)，用复核员令牌加载队列。首次没有工单时，按下节创建一条缺录音的演示记录。

本地训练及公开语料核对另需开发依赖。以下是可选步骤，使用独立工作副本执行，避免重建数据时覆盖已保留的实验。默认缓存目录为`~/.cache/driver-voice-verify`。下面用独立目录保存音频，完整流程见[数据准备与复现](docs/integration.md#公开语料与批量评测)。

```powershell
python -m pip install -e ".[dev,public-data]"
$cache = "D:/workspace/driver-voice"
$raw = Join-Path $cache "public_audio_raw"
$clips = Join-Path $cache "public_audio_clips"
python scripts/fetch_public_audio.py --raw-root $raw --clips-root $clips
$out = Join-Path $cache ("check-" + [guid]::NewGuid().ToString("N"))
python scripts/verify_public_sources.py --raw-root $raw --clips-root $clips --output-dir $out
```

## 仓库结构

定位一次判定优先看`verification`，要复现数字再看`evaluation`和`reports`。模型文件与训练数据分开存放，便于对照不同权重产生的结果。

```text
driver-voice-verify/
|-- src/driver_voice_verify/
|   |-- api/           HTTP接口和复核台
|   |-- audio/         解码、时间区间和声学特征
|   |-- adapters/      语音检测、声纹模型与复核辅助模块
|   |-- models/        播报过滤器和说话人编码器定义
|   |-- jobs/          异步任务、事件发布、消费和加密缓存
|   |-- verification/  逐段核验、模板存储、行程状态与校准
|   |-- data/          语料导入、分组和数据集构造
|   +-- evaluation/    片段、整段录音和耗时评测
|-- checkpoints/       分类器权重、训练摘要和校准阈值
|-- data/              样本清单、标注和本地生成的特征
|-- scripts/           下载模型、准备语料、训练与评测
|-- checks/            容器接口验收
|-- tests/             模型、接口和数据一致性测试
|-- reports/           评测结果、样本来源与接口返回
|-- docs/              联调说明和标注录音导入方法
+-- .github/           仓库协作与自动化配置
```

要用自有标注替换公开数据，可以先读[标注录音格式](docs/labeled-audio.md)。其中的起止时间对应原始录音，导入前要确认时间单位。

## API与处理结果

这里使用HTTP表单建单、JSON提交复核动作。服务没有对话接口或服务端推送事件流（SSE）。带录音的请求会等待本次推理和建单完成，再返回处理结果。后续人工进度通过行程详情查询。

下面的请求使用PowerShell 7。`Read-Host`读取业务系统令牌，示例行程号每次重新生成。只登记投诉时省略`file`和`audio_ref`。

```powershell
$api = "http://127.0.0.1:8090/api/v1"
$token = Read-Host "业务系统令牌" -MaskInput
$headers = @{ Authorization = "Bearer $token" }
$id = [guid]::NewGuid().ToString("N")
$form = @{
    trip_id = "trip-$id"
    driver_id = "driver-01"
    trigger = "passenger_report"
    risk_ref = "feedback-$id"
}
$case = Invoke-RestMethod -Method Post -Uri "$api/trip-reviews" -Headers $headers -Body $form
$case | Select-Object trip_id, state, signal, version
```

首次创建返回201，示例的`state`为`pending`，`signal`为`no_audio`，`version`为1。复核员调用`GET /api/v1/trip-reviews/{trip_id}`取详情，再向同一路径下的`/actions`提交补核申请。

```json
{
  "version": 1,
  "action": "request_recheck",
  "evidence_type": "recheck_request",
  "evidence_ref": "REQ-DEMO-001"
}
```

成功后状态变为`awaiting_recheck`。重复使用旧版本会收到409。上传文件和音频编号缺一项时返回422。若请求中断，先查询原行程，或保持原关键字段重试，避免把一次投诉拆成两张单。

## 安全与权限边界

业务系统使用`API_AUTH_TOKEN`注册模板、提交录音或登记行程。复核员使用`REVIEWER_API_TOKEN`读取队列和提交动作。越权访问返回403。操作人身份由服务端绑定，原始反馈号、录音号、补核依据和转交受理号分别登记。

模板库和复核单使用持久化存储。开启模板加密后仍需控制数据库、密钥、备份和上游录音的访问范围。项目按指定司机进行一对一比对，不提供全库搜人或自动封禁接口。

## 限制与已知问题

默认上传单文件上限为20 MB，音频时长上限为60秒。上游需要先从长行程中选择有使用依据的片段。多人同时说话依赖外部标注，漏标的重叠语音可能影响相似度。语音活动检测不会给说话人分配身份。

公开朗读、合成播报与不同车型、麦克风和道路噪声存在差异。真实场景里的回放录音、声音模仿、司机全程沉默和跨设备模板漂移需要另行验证。现有结果不能证明驾驶人身份或防伪能力。

## FAQ

联调时先找行程号和模板版本，再看是哪一步没有得到预期结果。

**没有注册模板能否先建单？** 可以先登记没有录音的争议。有录音时应先注册指定司机。

**没有录音和录音里没有可用语音有什么区别？** 前者是`no_audio`。例如只有播报且全部被过滤时，结果是`insufficient_audio`。

**复核提示为什么没有声纹分数？** 录音过短或全部重叠时没有完成比对，提示用来说明原因。

**发现匹配为什么还在待办里？** 录音线索和人工结论分别保存。结案需要独立核验回执。

**可以对同一行程重新上传另一段录音吗？** 相同关键编号会返回原单，变更音频编号会冲突。当前接口没有替换原单录音的操作。

**司机和乘客各说一句，结果会相互抵消吗？** 各片段分别保存。出现匹配时整单显示`match_present`。

**复核通过后会自动更新模板吗？** 不会。注册入口单独维护模板及版本。

**为什么本机耗时和报告不同？** 先核对解码方式、CPU线程、并发和是否包含提前返回的片段。

## 术语表

阅读报告时尤其要区分一段声音、一对样本和一趟行程。

| 术语 | 本项目中的含义 |
| --- | --- |
| VAD | 语音活动检测，找到录音中有人声的时间区间 |
| 声纹模板 | 由已登记说话人的语音生成的参考向量 |
| CAM++ | 将语音转换成说话人特征向量的模型 |
| 余弦相似度 | 比较两个向量方向接近程度的数值，与身份概率不同 |
| 同人对、异人对 | 注册样本和待测样本分别来自同一个人或不同人 |
| 误通过、自动误拒 | 异人达到接受阈值，或同人低于拒绝阈值 |
| 复核区间 | 落在两道阈值之间，需要人工查看的分数范围 |
| P95 | 样本耗时分布的第95百分位 |

一个司机可以参与多个样本对，一张行程单也可以包含多个语音窗口。因此，样本对复核占比和人工需要处理的行程比例必须分开统计。

## 路线图

优先增加司机未发声、同车多人重叠和跨设备录音的独立测试集，再测每类行程的检出、漏检和人工处理量。接入业务系统前，还需约定补充录音、证据保留和回执核验流程。排期[待补充]。

## 数据口径与免责声明

测试角色由公开朗读语音和合成导航构造。样本来源见[核对记录](reports/source-integrity/summary.json)。真实录音的采集授权、访问范围、保留期限和删除流程由使用方在接入前确认。声纹结果用于辅助复核，不能单独作为处罚依据。

代码采用[MIT许可证](LICENSE)。第三方模型、语料和依赖各自适用发布方条款。采购报价、硬件容量和每单处理成本为[待补充]。

## 更新记录

- 2027-01-02，新增可选的[异步服务](compose.async.yml)、事务Outbox、模板版本核对、加密结果缓存和故障恢复检查。记录[实测吞吐与并发条件](reports/async-recordings/README.md)。

以下按提交和本地复测范围记录，便于选择对应的模型和报告。

- 2027-01-01，本次联调（基于`19d1dc8`）修正了Silero动态维度的加载检查，保留启动推理校验。建单验收分别检查原请求重试和关联字段冲突。
- 2027-01-01，`19d1dc8`更新了行程一致性校验、模型输入检查和评测逻辑。
- 2026-12-31，`ef86b33`合入音频解码容量限制调整。此前的评测可在[历史记录](reports/README.md)中查阅。
