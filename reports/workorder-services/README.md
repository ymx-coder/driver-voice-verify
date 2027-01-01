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
