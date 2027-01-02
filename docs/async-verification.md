# 异步核验接入

上游业务已经拿到授权录音和登记司机编号，希望先收到任务编号，再查询哪些时间段值得回听。一个任务只比较一段录音与一个司机模板。异步接口返回逐段线索，人工处理由上游发起。需要直接写入片段复核单时，沿用同步核验接口。

## 请求经过哪些组件

上传请求由FastAPI校验服务令牌、司机编号、文件大小与重叠区间。接收成功表示录音和待发送事件已在MySQL中一起提交。即使此时消息服务短暂不可用，已接收的任务也有据可查。

```text
业务服务
   | POST /api/v1/verify/jobs + Idempotency-Key
   v
FastAPI -----> SQLite 检查司机模板版本
   | 同一事务
   +-------> MySQL voice_jobs + voice_outbox
   |                          |
   +-- 202 + 任务地址          v
                        Relay 读取到期事件
                              | RabbitMQ 确认接收后删除事件
                              v
                        voice.verify
                              |
                              v
  注册模板 <---- Redis <---- Worker ----> VAD、导航过滤、CAM++
                              |
                              +-- 成功：提交结果、清空载荷、ACK
                              +-- 可重试：事务写入下次事件、ACK
                              +-- 终止：清空载荷、登记死信事件、ACK
业务服务                      |
   | GET /api/v1/verify/jobs/{id}
   +-------> FastAPI ----> Redis 或 MySQL，再核对当前模板
```

RabbitMQ只携带任务编号和尝试次数。录音随任务加密暂存，Worker读取后在本机解码。这样短录音可以和事件一同提交，代价是数据库承担音频写入与日志开销。长行程应先评估对象存储、删除周期和授权范围。

## 一次提交如何处理多次投递

同一个业务请求重试时要沿用幂等键。请求摘要包含司机、模板版本标识、重叠区间和音频字节。相同键和内容返回同一个任务地址，内容变化返回409。若上游换了幂等键，服务会把它视作新请求。

```text
pending -- 认领 --> running -- 成功 --> done
                       |
                       +-- 暂时失败 --> retry -- 到期 --> running
                       |
                       +-- 输入无效、模板变化或次数耗尽 --> failed
                                                             |
                                                   voice.verify.dead
```

[任务仓储](../src/driver_voice_verify/jobs/store.py)用唯一键处理重复提交。Worker以MySQL会话锁排除同一任务同时执行，领取后立即提交事务，模型计算期间不持有行锁。若进程中断导致连接消失，下一次收到同一尝试的消息时会将已认领的尝试记作失败。正常重试分别等待1秒和2秒，总共最多执行3次。重复投递可能发生，已完结的任务与旧尝试会跳过推理。

[发布和消费进程](../src/driver_voice_verify/jobs/runner.py)使用发布确认和手动ACK。终态失败时由Outbox向死信队列发布事件，异常格式的队列消息则由RabbitMQ拒收并转入死信队列。排障时先按任务号查状态和失败原因。原音频清除后需上游重新授权提交，直接重发旧消息不会重新核验。

## 单机启动

需要Docker Compose、两个ONNX文件和仓库内的过滤权重。按[模型准备说明](integration.md)配置VOICE_MODEL_DIR。下面的PowerShell示例只用于首次启动空白环境。重启既有数据卷时复用原配置，密钥应保存在受控配置中。

```powershell
function New-VoiceSecret {
    python -c "import secrets; print(secrets.token_hex(32))"
}
$env:API_AUTH_TOKEN = New-VoiceSecret
$env:REVIEWER_API_TOKEN = New-VoiceSecret
$env:TEMPLATE_ENCRYPTION_KEY = New-VoiceSecret
$env:JOB_DATA_KEY = New-VoiceSecret
$env:JOB_DB_PASSWORD = New-VoiceSecret
$env:JOB_BROKER_PASSWORD = New-VoiceSecret
$dc = @('compose','-p','voice-lab','-f','compose.async.yml')
docker @dc up --build -d --scale worker=2
docker @dc ps
Invoke-RestMethod http://127.0.0.1:8090/readyz
docker @dc exec -T broker rabbitmqctl -q list_queues name consumers messages_ready messages_unacknowledged
```

健康检查反映API和模型初始化情况。还要看voice.verify的消费者数量及数据库中的待发送事件。默认镜像为MySQL 8.4、Redis 7.2和RabbitMQ 4。本次[本机实测](../reports/async-recordings/README.md)使用已有镜像，具体版本见报告。可用MYSQL_IMAGE、REDIS_IMAGE和RABBIT_IMAGE覆盖镜像标签。多进程共享单机模板卷，不支持将SQLite文件挂到多台主机并发写入。

### Relay and worker lifecycle

Relay serializes batches with a schema-scoped session lock, but commits the
read transaction before waiting for broker confirmation. Confirmed batches
are deleted in a separate short transaction; a crash before deletion can
repeat delivery. Worker job locks are also schema-scoped.

When upgrading from a release using the old named-lock format, stop the old
relay and all old workers before starting the updated ones. Keep the database,
outbox and queue intact; the updated processes continue durable pending jobs.

`JOB_WORKER_TIMEOUT_SECONDS` (default 300 in Compose) limits one task in a
dedicated worker process, including the database task lifecycle. If the
deadline expires, the process exits without acknowledging the delivery. The
Compose restart policy restarts the process, and the existing worker-lost
recovery records a failed attempt. Configure the limit above expected normal
processing time. This is not a cancellation API for an individual model call.

## API示例

注册和核验都使用业务令牌。示例中 enrollment.wav 和 trip.wav 分别是授权注册样本与待核录音。请求中可增加 overlap_intervals 表单字段标记多人重叠区间，格式与同步接口相同。

```powershell
$auth = "Authorization: Bearer $env:API_AUTH_TOKEN"
$base = 'http://127.0.0.1:8090'
curl.exe -fsS -H $auth -F "driver_id=D100" -F "files=@enrollment.wav" "$base/api/v1/drivers/enroll"
$job = curl.exe -fsS -H $auth -H "Idempotency-Key: review-251-recording-1" -F "driver_id=D100" -F "file=@trip.wav" "$base/api/v1/verify/jobs" | ConvertFrom-Json
curl.exe -fsS -H $auth "$base$($job.url)"
```

提交返回202。查询返回id、state、attempt、reason和result。done时查看result.segments的时间区间、过滤状态和相似度。failed时根据reason检查音频、模板或模型服务。司机模板删除或重注册后，旧任务查询返回404。

## 存储边界

模板库仍由SQLite管理。Redis只缓存加密模板和已完成结果，分别保留120秒和30秒。模板缓存绑定登记记录和编码器，使用前核对当前版本。删除后重新注册，即使版本号重新从1开始，也不会沿用旧缓存。Redis不可用时从原存储读取。缓存没有承担任务去重和状态判断。

MySQL保存任务状态、司机编号、请求摘要以及加密载荷或结果。终态清除录音字段，Relay每分钟分批清理超过24小时且没有待发事件的终态记录。清理后幂等键可以重新使用。排队任务和故障期间的积压需要单独监控。数据库备份和日志要独立管理。服务令牌面向单一上游，当前没有按多个合作方隔离任务。接入真实车队前需要完成授权、权限划分、保留和删除流程的验收。
