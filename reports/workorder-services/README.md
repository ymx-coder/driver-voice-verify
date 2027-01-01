# MySQL 与 Redis 双实例工单联调（2027-01-01）

在 Windows 本机 Docker Linux 容器的独立隔离网络中，启动 1 个 MySQL 容器（`mysql:latest`，实测版本 `26.10.0`，InnoDB 工单库）、1 个 Redis 容器（`redis:latest`，实测版本 `8.12.2`，禁用持久化）以及 2 个独立 FastAPI 服务容器（`voice-verify-api` 与 `workorder-secondary`，`APP_ENV=production`，共用同一 `TRIP_MYSQL_URL` 与 `TRIP_REDIS_URL`）。测试使用独立随机生成的业务令牌、复核员令牌与数据库口令，无录音、无真实用户数据、无模型推理。

脚本通过真实 HTTP 请求交替并并发访问两个 API 进程，验证跨进程幂等建单、关联字段冲突、乐观锁并发处置、跨实例详情一致性及 Redis 待办计数缓存失效。

| 检查项 | 实测口径 | 结果 |
| --- | --- | ---: |
| 联调轮数 | 独立行程逐轮完整建单、补核、结案 | 10 轮 |
| 跨实例并发同参数建单 | 每轮 16 并发分摊到 2 个实例，核对 201、同 `trip_id` 与 `version=1` | 160/160 |
| 修改关键字段重复建单 | 每轮变更 `risk_ref` 重试，核对拒绝覆盖 | 10/10 返回 409 |
| 跨实例并发旧版本复核 | 每轮 8 并发以 `version=1` 提交 `request_recheck` | 10 胜 / 70 冲突（每轮 1 胜 7 冲） |
| 跨实例结案与历史一致 | 实例 B 结案后由实例 A 读详情，核对 `verified`、`version=3`、2 条历史 | 10/10 |
| 待办计数鉴权与失效 | 业务令牌查 `/queue/count` 返 403；建单 +1，补核可见，结案后双节点归回初值 | 通过 |

同时在隔离容器中连接真实 MySQL 与 Redis 执行定向测试套件（[test_mysql_trip_review.py](../../tests/test_mysql_trip_review.py) 与 [test_trip_pending_count.py](../../tests/test_trip_pending_count.py)），覆盖跨进程并发建单、版本冲突、凭据防复用与回滚、带音频建单前核对模板版本、损坏行跳过分页、`WATCH/MULTI/EXEC` 并发失效及 Redis 故障降级查库，共 9/9 通过；全套 Linux pytest 回归为 254 passed、3 skipped、0 failed（跳过项来自容器内无 Node 或未开启宿主机独立权重路径的既有条件）。

数据仅用于无录音工单路径在双 API 进程共享 MySQL 与 Redis 下的功能与一致性验证，不代表高并发压测吞吐、带音频推理耗时或生产多节点容灾能力。原始指标见 [metrics.json](metrics.json)，联调脚本见 [checks/workorder_services.py](../../checks/workorder_services.py)，后端编排见 [docker-compose.backend.yml](../../docker-compose.backend.yml)。

## 镜像版本与复现边界

此处报告记录的是本机实际运行的官方镜像：

- `mysql:latest`，MySQL `26.10.0`，`mysql@sha256:fc2e8fbc84d4faa389a761fa6033df1b4a40b21b4dc50b69eb5c2a8b0ac8adc3`
- `redis:latest`，Redis `8.12.2`，`redis@sha256:1a83f8503a70bf0197c8a1dbf96a12ade5954714e9170955cc6e9159431b7a71`

Compose 默认使用 `latest`，标签可能随时间更新；需要确定性复跑时，在启动前分别设置 `WORKORDER_MYSQL_IMAGE` 和 `WORKORDER_REDIS_IMAGE` 为上述完整摘要引用。不要对已有数据卷直接进行未经验证的跨版本升级。

## 最新镜像独立回归复验（2027-01-01）

在另一套全新内部 Docker 网络中启动上述 MySQL、Redis 实例，使用只读源代码挂载和临时测试库，运行 `pytest` 8.4.2 / `pytest-asyncio` 0.26.0。首次定向 MySQL/Redis 测试 9/9 通过；全量复验发现多音轨日志测试依赖根 logger，而应用日志按设计关闭传播，改为捕获源 logger 后继续验证，保留实际音轨选择断言。另修复预训练权重测试的环境变量隔离问题，显式传入收集阶段的路径。

- 最终 Docker 全量：**255 passed、2 skipped、0 failed**，44.62 秒。真实 MySQL、Redis 和 CAM++、Silero ONNX 均接入；模型测试使用本机只读权重，检查静音和 192 维单位范数嵌入，不代表识别准确率。
- Docker 中缺少 Node 的两个前端用例，另在 Windows Node v26.15.1 实际复跑：**2 passed、0 failed**。
- 合计 257 个不同用例均执行通过（两个环境分别覆盖，不宣称一次容器运行无跳过）。原有依赖与日志脱敏策略不变。

模型文件 SHA-256：`campp.onnx` `e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25`；`silero_vad.onnx` `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`。

## 复跑

使用 [docker-compose.yml](../../docker-compose.yml) 与 [docker-compose.backend.yml](../../docker-compose.backend.yml) 启动独立的 MySQL、Redis 及两个指向同一 `TRIP_MYSQL_URL` 与 `TRIP_REDIS_URL` 的 API 实例后，在包含 `httpx` 的环境中设置对应令牌并运行：

```powershell
python -X utf8 checks/workorder_services.py `
  --first http://voice-verify-api:8090 `
  --second http://workorder-secondary:8090 `
  --rounds 10 `
  --output ./workorder-services-new.json
```

输出文件要求事先不存在；运行前确保两个 API 实例的 `/readyz` 均就绪，且测试库独立于任何业务数据。
