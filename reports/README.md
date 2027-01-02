# 声纹复核评测记录

本页汇总当前可复核评测账本：
- **120 段多事件模拟录音端到端实测（最新）**：[mixed-trips-120/README.md](mixed-trips-120/README.md)（100 正例命中目标司机 **89/100**、20 冒充负例误匹配 **0/20**、480 事件 VAD **480/480**、导航拦截 **240/240**，校准阈值 `[0.4169, 0.6369)`，逐单账本见 [ledger.json](mixed-trips-120/ledger.json)）。
- **异步核验吞吐与故障恢复（MySQL + Redis + RabbitMQ）**：[async-recordings/README.md](async-recordings/README.md)（双 Worker 8 并发 100×3 秒录音 **14.83 → 19.47 段/秒**，推理路径 P95 **130.89 → 92.76 ms**）。
- **片段级播报过滤与唯一 EER 口径**：[voice-19d1dc8/metrics.json](voice-19d1dc8/metrics.json)（自然对话召回 **585/614**、导航过滤 **386/386**、唯一 EER 口径 **0.49%**，脚本出处 `scripts/run_eval.py` → `verification/calibrator.py::compute_eer`）。
- **同步建单与复核接口联调**：[voice-19d1dc8/docker-flow.json](voice-19d1dc8/docker-flow.json)。

看声纹核验的效果，先从一段完整录音看起。司机说了话，声音却没通过播报过滤，后面的声纹模型连这段语音都拿不到。只看完成比对的样本，很容易漏掉这类问题。

## 从一段录音看处理结果

[接口验收脚本](../checks/docker_flow.py)取[样例清单](../data/sample_wavs_manifest.json)中的第一段混合录音，用同一说话人的其他录音注册模板。采用默认校准阈值，[这次回放](trip-review/docker-flow.json)得到了5个片段。

| 录音位置 | 处理结果 |
| --- | --- |
| 0.640至3.072秒 | 与注册模板匹配 |
| 4.416至5.792秒 | 被播报过滤器拦下 |
| 5.952至6.816秒 | 被播报过滤器拦下 |
| 8.000至10.400秒 | 与注册模板不匹配 |
| 11.776至14.240秒 | 被播报过滤器拦下 |

返回结果中，`compared_segment_count`为2，`filtered_broadcast_count`为3，整单信号是`match_present`。把同一段录音的前16秒全部标记为重叠语音后，两个计数都变为0。此时仍有一条人工复核提示，信号变为`inconclusive`。

## 批量评测

下面的结果来自本次Docker运行，使用Silero VAD和CAM++的ONNX模型。[原始结果](trip-review/metrics.json)保存了运行参数、样本来源和各项计数，[校准记录](trip-review/calibration_thresholds.json)保存了声纹阈值。

### 哪些声音在比对前被过滤了

5,973个三秒片段按说话人和录音分组。训练集有3,473段，验证集和校准集各750段，测试集1,000段。验证集用来选播报过滤阈值，校准集用来选声纹阈值。

过滤阈值取0.65。测试集中，614段自然对话放行585段，召回率为95.28%，其中包含乘客语音。386段导航播报全部被过滤。这386段来自51个导航源文件，来源分布见[语料核对记录](source-integrity/summary.json)。

### 有多少异人样本对被误判为匹配

从标注为自然对话的录音中构造同人对和异人对。注册用的整条录音退出后续比对。下表中的两组阈值使用同一批测试样本。

| 下界和上界 | 异人误通过 | 同人自动误拒 | 进入复核区间 |
| --- | --- | --- | --- |
| 固定阈值0.38和0.62 | 11对，共4,896对 | 0对，共306对 | 20.704% |
| 校准阈值0.4169和0.6369 | 2对，共4,896对 | 0对，共306对 | 14.591% |

复核占比以全部5,202对为分母。落在复核区间的同人对单独统计，自动误拒为零时，仍会有同人样本需要复核。

### 一段完整录音能否找到司机的声音

早期 20 段固定阈值评测仅作为历史记录保留（18/20）。当前主口径以冻结的 **120 段 16 秒混合录音**（[mixed-trips-120/README.md](mixed-trips-120/README.md)，校准阈值 `[0.4169, 0.6369)`）为准：100 段正例行程中 **89/100** 命中目标司机（10 条在播报过滤被误滤、1 条落人工复核、0 条误拒），20 段不含目标司机的冒充负例行程误判匹配 **0/20**，全部 480 个事件 VAD 检出 480/480、240 条导航全部拦截。

### 三秒音频要处理多久

运行机器使用Intel Core i9-14900HX，设置2个计算线程，并发为1。每种解码路径预热5次，计时从解码到返回判定，网络、模板注册和工单写入另计。

| 解码方式 | 全部100段的P95 | 完成声纹比对的79段的P95 |
| --- | --- | --- |
| PyAV | 243.67 ms | 231.45 ms |
| FFmpeg命令行 | 352.06 ms | 360.39 ms |

全部100段里包含提前返回的样本。比较耗时时要用同一列。[上一次Docker运行](docker-onnx-20261231/eval_report.md)里，PyAV处理全部样本的P95为169.98 ms。比较两个版本的性能时，尽量保持机器负载、线程数和预热次数一致。

三秒耗时测试和模拟录音共用了46个源片段。两组测试分别看延迟和司机检出情况，样本数分开统计。

## 在本机重跑

按[接入指南](../docs/integration.md#公开语料与批量评测)准备模型和公开语料，保留同一终端里的`VOICE_MODEL_DIR`、`VOICE_CLIP_DIR`和`FILTER_THRESHOLD`。在仓库根目录运行下面的PowerShell命令。评测容器读取本地音频，使用单独的临时数据库。

```powershell
$run = "reports/run-" + (Get-Date -Format yyyyMMdd-HHmmss)
$env:VOICE_EVAL_DIR = (New-Item -ItemType Directory -Path $run).FullName
$env:THRESHOLD_MODE = "fixed"
docker compose -f docker-compose.yml -f docker-compose.eval.yml run --build --no-deps --rm -T voice-verify-api
Get-Content -Encoding UTF8 "$run/eval_report.md"
```

这次多段录音评测使用固定阈值。要与默认服务对照，把`THRESHOLD_MODE`改为`calibrated`后另建目录再跑一次。后续启动服务时，Compose也会读取这个变量。

[评测容器配置](../docker-compose.eval.yml)使用Compose的`!override`语法。如果解析配置时提示无法识别这个标签，请升级Docker Compose。

[返回项目首页](../README.md)
