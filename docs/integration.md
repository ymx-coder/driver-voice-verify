# 行程复核接入与评测指南

[返回项目首页](../README.md)

这份指南按联调顺序组织。先用没有录音的请求检查身份、建单和回执，再用一段公开样例检查模型，最后复现批量评测。这样第一次接入的同事不必为了调试一条工单，先把所有音频下载到本地。

[检查服务](#检查服务) | [登记和处理争议](#登记和处理争议) | [核验一段录音](#核验一段录音) | [准备公开语料](#公开语料与批量评测) | [故障定位](#故障定位)

## 检查服务

按[首页的快速开始](../README.md#快速开始)启动服务。下文默认使用PowerShell 7，在仓库根目录运行。`docker compose`会从项目的`.env`读取本地配置。PowerShell本身不会把文件内容自动导入当前进程，直接请求接口时还需要给客户端提供令牌。

### 先确认模型和凭据

`/healthz`用于确认进程能响应。`/readyz`同时给出已加载的模型、阈值来源和认证开关。联调时先检查实际工作模式，尤其是更换模型目录之后。

```powershell
$origin = "http://127.0.0.1:8090"
$api = "$origin/api/v1"
$ready = Invoke-RestMethod "$origin/readyz"
$ready | Select-Object ready, vad_mode, campp_mode, audio_decoder_backend, thresholds_source
$ready.thresholds
$ready | Select-Object auth_enabled, reviewer_auth_enabled, template_encryption_enabled
```

默认演示应使用`silero_onnx`、`campp_onnx`和`pyav`。校准模式下，`thresholds_source`显示`calibration_split_artifact`。换成`fixed`模式会改变判断区间。比较两次结果前，记下当前`encoder_id`、`filter_threshold`和上下界。

### 配置分别由谁使用

下面几项决定运行时读哪份文件、谁能提交动作、模板重启后能否继续使用。

| 变量 | 谁读取 | 如何核对 |
| --- | --- | --- |
| `VOICE_MODEL_DIR` | Docker Compose | 指向宿主机上包含两个ONNX文件的目录，容器内挂载到`/models`。 |
| `FILTER_THRESHOLD` | 播报分类器 | 随仓权重对应0.65。重新训练后核对新训练摘要。 |
| `THRESHOLD_MODE` | 核验服务 | 默认`calibrated`，使用校准文件。`fixed`使用固定上下界。 |
| `API_AUTH_TOKEN` | 业务接入方 | 注册模板、核验录音和创建行程复核单。 |
| `REVIEWER_API_TOKEN` | 人工复核端 | 读取待办、查看详情和提交处理动作。 |
| `REVIEWER_ID` | 服务端 | 绑定到复核身份。前端提交动作时无需自己拼接操作人。 |
| `TEMPLATE_ENCRYPTION_KEY` | 模板库 | 单独保管的模板加密密钥。换机恢复时与模板库配套使用。 |
| `INFERENCE_CONCURRENCY` | 推理工作线程入口 | 默认允许2个并发推理任务。具体容量要在目标机器上压测。 |

令牌代表访问权限，模板密钥用于恢复已经写入的数据。两类配置要独立管理。临时切换测试账号不需要更换模板密钥。服务重启后旧模板不可读时，先核对密钥来源、存储卷和编码器版本，再决定是否重新注册。

## 登记和处理争议

这里以一条乘客反馈为例。上游客服系统已经生成反馈编号，复核台用行程编号关联资料。补核申请和补核结果分别产生新的编号，方便日后按编号追查。

### 准备两个角色

使用两只不同的请求头。以下示例读取首页配置时设置的两枚令牌，后续命令复用它们。变量只在当前终端有效。

```powershell
$env:API_AUTH_TOKEN = Read-Host "业务系统令牌" -MaskInput
$env:REVIEWER_API_TOKEN = Read-Host "复核员令牌" -MaskInput
$client = @{ Authorization = "Bearer $env:API_AUTH_TOKEN" }
$reviewer = @{ Authorization = "Bearer $env:REVIEWER_API_TOKEN" }
$tag = [guid]::NewGuid().ToString("N")
```

如果使用网页操作，打开[复核台](http://127.0.0.1:8090/)，在复核员凭据输入框中使用第二枚令牌。下面的动作和页面上的按钮更新同一张单，选其中一种方式操作即可。

### 提交没有录音的行程

创建接口读取表单。`trigger`支持乘客反馈`passenger_report`和身份预警`identity_alert`。为了让重试保持一致，先在上游生成并保存`trip_id`和`risk_ref`，用同一份表单重试。

```powershell
$form = @{
    trip_id = "example-$tag"
    driver_id = "driver-$tag"
    trigger = "passenger_report"
    risk_ref = "feedback-$tag"
}
$created = Invoke-RestMethod -Method Post -Uri "$api/trip-reviews" -Headers $client -Body $form
$detail = "$api/trip-reviews/$($created.trip_id)"
$created | Format-List trip_id, driver_id, signal, state, version
```

这时没有上传文件，`signal`是`no_audio`。如果已知录音编号，也要等能够一并提交文件时再传入。只传`audio_ref`或只传`file`都会触发请求校验。对于已建的缺录音行程，后来拿到录音不能借用建单接口覆盖原单。

### 读取队列和详情

请求列表时，用`limit`控制本次读取条数，`offset`表示跳过多少条。界面刷新后当前条目可能已移出待办，查看历史应直接按行程号查详情。

```powershell
$page = Invoke-WebRequest "$api/trip-reviews?limit=20&offset=0" -Headers $reviewer
$page.Headers["X-Total-Count"]
$page.Headers["X-Has-More"]
$current = Invoke-RestMethod -Uri $detail -Headers $reviewer
$current | Format-List trip_id, version, state, signal, recommended_action
```

队列显示`pending`和`awaiting_recheck`两类待办。详情里的`recommended_action`供复核人员参考。要显示当前处理进度，应读取`state`和`history`。

### 发起补核并登记结果

本例用两个模拟编号演示“申请补核”和“核验通过”。在实际接入时，先从独立身份核验系统取得申请回执，确认核验结果已经出具后再调用第二步。示例函数每次使用上一条响应里的`version`。

```powershell
function Send-TripAction {
    param([string]$DetailUri, [hashtable]$Fields)
    $request = @{
        Method = "Post"
        Uri = "$DetailUri/actions"
        Headers = $reviewer
        ContentType = "application/json; charset=utf-8"
        Body = [Text.Encoding]::UTF8.GetBytes(($Fields | ConvertTo-Json -Compress))
    }
    Invoke-RestMethod @request
}

$waiting = Send-TripAction $detail @{
    version = $current.version
    action = "request_recheck"
    evidence_type = "recheck_request"
    evidence_ref = "application-$tag"
}
$waiting | Format-List state, version

$verified = Send-TripAction $detail @{
    version = $waiting.version
    action = "verify"
    evidence_type = "identity_recheck"
    evidence_ref = "result-$tag"
}
$verified | Format-List state, version
$verified.history | Format-Table
```

从新单开始执行，状态依次为`pending`、`awaiting_recheck`和`verified`，版本依次为1、2、3。结案后再提交旧动作会收到409。刷新详情可以看到已有的核验记录。

### 转交线下处理

已经核验通过的行程不会再次进入待办。下面另建一条身份预警，演示人工决定转交的情形。`evidence_ref`指向支撑这个决定的记录，`referral_ref`是接收方出具的受理单号。

```powershell
$otherForm = @{
    trip_id = "transfer-$tag"
    driver_id = "driver-$tag"
    trigger = "identity_alert"
    risk_ref = "risk-$tag"
}
$other = Invoke-RestMethod -Method Post -Uri "$api/trip-reviews" -Headers $client -Body $otherForm
$referred = Send-TripAction "$api/trip-reviews/$($other.trip_id)" @{
    version = $other.version
    action = "refer"
    evidence_type = "offline_review"
    evidence_ref = "finding-$tag"
    referral_ref = "receipt-$tag"
}
$referred | Format-List trip_id, state, version
```

转交完成后，状态为`referred`。这表示已记录受理凭据，后续处理进度由接收方维护。要把两个系统的状态展示在同一页面，需要通过受理单号到上游查询。

### 请求超时后的处理

上游建单和复核员提交动作使用不同的重试方式。先确认是哪类请求丢失了响应，再决定要不要重发。

```text
客户端未收到完整响应
  |
  +-- 创建行程
  |     |
  |     +-- 保留原行程号、司机号、触发类型和凭据编号
  |     +-- 用相同内容重试，核对返回的版本和当前状态
  |
  +-- 提交复核动作
        |
        +-- 先读取行程详情
        +-- 历史中已有本次回执 --> 显示处理结果
        +-- 历史中没有该回执 --> 核对当前状态和版本再决定
```

对同一`trip_id`，建单接口比较`driver_id`、`trigger`、`risk_ref`和`audio_ref`。关键字段一致会返回已有单据，HTTP仍为201。该判断没有逐字节比较上传音频。录音编号要稳定对应同一份音频，改变文件或重叠标注后复用原编号不会触发重算。

## 核验一段录音

下面的步骤使用演示语料模拟身份。准备自己的录音时，先按业务授权确定允许处理的用途、时长与访问范围。不要把客户的音频文件、凭据或真实身份编号提交到仓库。

### 注册模板怎么建立

`POST /api/v1/drivers/enroll`使用`multipart/form-data`。表单里放一个`driver_id`和名为`files`的多个文件。当前接口最多接收16个注册文件，上传时按本次注册总字节预算检查。默认限制见[运行配置](../src/driver_voice_verify/config.py)。

[核验流程](../src/driver_voice_verify/verification/pipeline.py)会逐条检查录音。超过默认三秒窗口时，注册取录音中心区域。尽量让司机独自连续说话，避免中间恰好是静音或导航。每条录音得到一份向量，先逐条归一化，再取均值并归一化，形成一份参考模板。

返回值中的`sample_count`记录本次用于登记的样本数，`embedding_dim`是向量维数，`template_version`供后续核验对照。如果登记过程中主编码器不可用，先恢复模型，再使用一致的编码器重新登记。

### 提交带音频的行程

带录音建单时文件字段改为单数`file`。上游已有多人重叠标注时，`overlap_intervals`作为表单中的JSON字符串发送。以下是两个示例区间，每个时间都相对当前上传片段开头计算。

```json
[
  {"start_sec": 1.2, "end_sec": 1.8},
  {"start_sec": 6.0, "end_sec": 6.9}
]
```

最多接受64个区间。重叠或相邻区间会合并。若从一趟长行程截取第120秒到第136秒的录音，原始时间轴上的121.2秒对应这个片段的1.2秒。偏移量应在发送前统一转换。

### 两条复核路径怎么选

已有业务单号且需要记录处理结论时用行程入口。只有一段音频要检查模型行为时，调用单独的录音核验入口。两条路径会用到同一套声纹模型，但工单粒度不同。

| 入口 | 返回结果 | 后续操作 |
| --- | --- | --- |
| `POST /api/v1/trip-reviews` | 行程状态、汇总线索、每个窗口的时间和判定 | `GET /api/v1/trip-reviews/{trip_id}`查看历史，`POST /actions`登记处理动作 |
| `POST /api/v1/verify/recording` | 录音中各段的核验明细、当前模板版本 | 需要人工查看的片段走`GET /api/v1/reviews`与`POST /api/v1/reviews/{ticket_id}/resolve` |

行程入口明确关闭逐段创建复核工单的选项，避免一趟行程出现多张重复待办。一次排查中若两种接口都调用过，查看结果时要分清行程号与片段工单号。

### 用公开样例复核输入和输出

[容器验收脚本](../checks/docker_flow.py)从`mixed_vad_eval_trips`取第一段混合录音。先收集里面所有发声片段对应的原录音编号，再从同一模拟司机的其他录音选4段注册。这样注册与待测窗口不会出自同一条原录音。

在准备好下一节的语料后，按下面的命令查看`TRIP-01`标注。对照[本次接口实测](../reports/voice-19d1dc8/docker-flow.json)，可定位一段标注被切成多个窗口的情况。

```powershell
$manifest = Get-Content ./data/sample_wavs_manifest.json -Raw -Encoding UTF8 | ConvertFrom-Json
$trip = $manifest.mixed_vad_eval_trips[0]
$trip.ground_truth_intervals | Format-Table start_sec, end_sec, speaker_role, segment_id
$sample = Get-Content ./reports/voice-19d1dc8/docker-flow.json -Raw -Encoding UTF8 | ConvertFrom-Json
$sample.with_audio.segments | Format-Table start_sec, end_sec, decision
```

标注的导航事件约在4.3到6.7秒，实际检测窗口分别为4.416到5.792秒、5.952到6.816秒。两个窗口都被过滤，按事件统计时它们属于同一次播报。用窗口数当作发声事件数会重复计算。

## 公开语料与批量评测

仓库保留了清单、权重和报告。批评测还需要本地的`features.npy`、`data/sample_wavs`和音频片段缓存。只想验证工单流转时，可以停在上面的缺录音示例。

### 第一次准备数据

使用单独的工作副本运行数据生成脚本。脚本会更新`data`中的派生文件和清单。若本机已有同一版本的缓存与数据文件，直接设置路径并从来源校验开始。

```powershell
python -m pip install -e ".[dev,public-data]"
$cache = "D:/workspace/driver-voice"
$raw = Join-Path $cache "public_audio_raw"
$env:VOICE_CLIP_DIR = Join-Path $cache "public_audio_clips"
python scripts/fetch_public_audio.py --raw-root $raw --clips-root $env:VOICE_CLIP_DIR
```

[构建脚本](../scripts/fetch_public_audio.py)负责获取公开数据和生成模拟语音。原始音频放在`public_audio_raw`，处理后的片段放在`public_audio_clips`。后者应包含与[片段清单](../data/segments.jsonl)中`path`相对应的相对路径。

```powershell
$out = Join-Path $cache ("source-check-" + [guid]::NewGuid().ToString("N"))
python scripts/verify_public_sources.py --raw-root $raw --clips-root $env:VOICE_CLIP_DIR --output-dir $out
```

选择新的输出目录，避免与旧校验记录混在一起。可参考[已有来源核对](../reports/source-integrity/summary.json)。源文件数量和派生片段数并不相等，多条带不同背景的导航片段可能使用同一条播报底音。

### 重跑容器验收

在当前终端中保留前文两枚独立令牌和`VOICE_CLIP_DIR`。已按网页演示运行过一次也可以继续，脚本为本次测试生成独立司机编号和行程号。

```powershell
python -X utf8 checks/docker_flow.py
```

脚本会检查相同行程重试、编号冲突、错误角色、独立回执、整段重叠和模板版本。最后删除本次创建的测试模板。使用测试数据库运行，历史行程记录会保留在服务卷中。

### 批量比较阈值和延迟

使用能识别`!override`的Docker Compose版本。评测容器挂载模型、数据与音频缓存，使用独立的临时模板库。实验结果写到宿主机的新目录，不需要停止已启动的API。

```powershell
$env:VOICE_MODEL_DIR = (Resolve-Path ./models).Path
$env:FILTER_THRESHOLD = "0.65"
$env:THRESHOLD_MODE = "fixed"
$run = "reports/run-" + (Get-Date -Format yyyyMMdd-HHmmss)
$env:VOICE_EVAL_DIR = (New-Item -ItemType Directory -Path $run).FullName
docker compose -f docker-compose.yml -f docker-compose.eval.yml run --build --no-deps --rm -T voice-verify-api
Get-Content -Encoding UTF8 "$run/eval_report.md"
```

本次[运行记录](../reports/voice-19d1dc8/metrics.json)中的多段录音评测使用固定阈值。改为`calibrated`时，另建输出目录并保持其他参数一致。终端里的`THRESHOLD_MODE`也会影响后续启动的API，回到默认服务时要切回校准模式。

### 看懂不同分母

先找`test_speaker_verification`。其中`pair_stats`列出未经过滤的样本对，`filtered_conditional`列出实际通过播报过滤的样本对。这两个集合能回答不同的问题。

```text
同人对 306
  +-- 25对在播报过滤时退出
  +-- 281对进入声纹比对
        +-- 277对达到接受阈值
        +--   4对落入复核区间
        +--   0对低于拒绝阈值
```

同人自动误拒为零时，依然有29对没有自动通过。其中25对要排查过滤器，另外4对需要查看声纹得分与注册样本。把这两类样本放进同一条“误拒”记录，会让模型维护者难以判断应改哪个环节。

再看`end_to_end_vad_trips_test`，这一部分把判定时间与模拟角色发声范围做关联。最后看`latency_benchmark_3s_cpu`，分别比较全部请求和真正运行声纹模型的请求。录音评测和耗时测试共用46个源片段，不能把两者相加当作独立样本。

### 单独验证本机的两个ONNX模型

安装开发依赖后，可以在宿主机上用静音和合成测试音频检查模型是否能工作。普通测试会通过[环境隔离夹具](../tests/conftest.py)清除模型路径，避免开发机配置影响其他用例。下面单独运行依赖本机权重的那一项测试，让它读到刚设置的路径。

```powershell
$env:CAMPP_ONNX_PATH = (Resolve-Path ./models/campp.onnx).Path
$env:SILERO_VAD_ONNX_PATH = (Resolve-Path ./models/silero_vad.onnx).Path
python -m pytest -q --noconftest tests/test_inference_contracts.py::test_installed_pretrained_onnx_models
```

这项测试会检查静音检测、192维声纹向量和归一化结果。只对这一项使用`--noconftest`。建议另开终端执行，以免宿主机模型路径覆盖后续Compose服务使用的容器路径。

## 故障定位

服务状态、请求参数和音频质量会产生不同类型的失败。先检查健康接口和状态码，再查看模型输出。

| 现象 | 核对方法 |
| --- | --- |
| 启动时报模型加载失败 | 先跑`prepare_models.py --check-only`，再确认宿主机目录挂进容器，检查日志中最先出现的错误。 |
| 状态为401或403 | 核对当前使用的是哪种令牌，确认容器已加载最新配置。 |
| 提交录音返回422 | 核对文件与音频编号是否成对出现、区间是否为秒、文件大小和时长是否超限。 |
| 有人工复核提示但比对数是零 | 查看是否全部重叠、语音过短或没有有效窗口。计数依据是实际得分。 |
| 复核动作返回409 | 查询当前版本、是否已经结案、回执号是否与先前资料重复。 |
| 启动后队列里找不到历史订单 | 检查Compose项目名和数据库卷。已完成行程通过详情接口查。 |

重现模型加载问题时，保留模型文件摘要、输入输出形状、ONNX Runtime版本和最早的异常。随仓下载的Silero模型使用动态帧长和动态输出状态形状，加载时还会用实际的576点输入检查语音概率与状态形状。元数据校验和推理校验分别覆盖不同的错误。
