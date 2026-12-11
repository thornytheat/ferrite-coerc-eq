# 数据契约与接口规范（`ferrite_coerc_eq`）

## 1. 核心数据契约

### 1.1 测磁舟次输入记录（`CalcineBoatRecord`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `boat_id` | `str` | 窑舟唯一标识，规范排序第三键 |
| `kiln_zone` | `str` | 预烧温区编码（`KZ-A` / `KZ-B` / `KZ-C` / `KZ-D`），规范排序第一键 |
| `fired_ts` | `int` | 烧成完成时间戳（秒），规范排序第二键，用于窗口边界裁剪 |
| `fe_sr_ratio` | `float \| None` | 铁锶摩尔比（支持缺失哨兵隔离） |
| `peak_temp_c` | `float \| None` | 预烧峰值温度（°C） |
| `drum_rpm` | `float \| None` | 窑筒转速（r/min） |
| `o2_kpa` | `float \| None` | 窑内氧分压（kPa） |
| `hcj_ka_m` | `float` | 实测内禀矫顽力 $H_{cj}$（kA/m） |
| `boat_mass_kg` | `float` | 舟内有效装料质量（kg），`<= min_active_boat_mass_kg` 视为空舟 |
| `dopant_grade` | `str` | 掺杂品级，常规为 `STD`，高矫顽长尾粉料为 `La-Co` / `La-Co-Ca` |
| `is_padded` | `bool` | 显式填充槽位标志，`True` 时对统计量与梯度零贡献 |

### 1.2 预烧工艺规则（`OxideScaleRule`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `rule_version` | `str` | 规则版本号（例如 `kiln-rule-2026.01`） |
| `feature_means` | `tuple[float, ...]` | 4 维特征基准均值 |
| `feature_scales` | `tuple[float, ...]` | 4 维特征基准尺度（零值或极小值自动触发保护） |
| `missing_sentinels` | `tuple[float, ...]` | 缺失哨兵值列表（默认 `-999.0`, `-9999.0`） |
| `ridge_lambda` | `float` | 加权岭回归正则系数 |
| `learning_rate` | `float` | 梯度步进学习率 |
| `grad_clip_norm` | `float` | 梯度 L2 范数裁剪阈值 |
| `rule_digest` | `str` | 规则参数 SHA-256 确定性摘要 |

### 1.3 SQLite WAL 持久化表结构

- `calcine_rules`：保存各版本预烧工艺规则参数、边界配置 JSON、`rule_digest` 与激活状态 `is_active`。
- `lot_receipts`：以 `batch_key` 为主键记录 `payload_hash`、`rule_version`、`status`（`committed` / `retracted`）、接受/隔离计数及对应 `checkpoint_revision`。
- `checkpoints`：以 `checkpoint_id` 为主键保存模型权重向量 `weights_json`、乐观锁修订号 `revision`、绑定 `rule_version` 与 `rule_digest`、累计样本数及残差 MAE。
- `checkpoint_history`：保存每次提交、换版与撤回前的完整权重与修订快照，支撑迟到窑次撤回后的确定性回滚。

## 2. HTTP API 规范

所有响应均返回 `application/json; charset=utf-8`。

### `GET /healthz`
返回服务状态、SQLite 路径及当前生效规则版本：
```json
{"status": "ok", "active_rule_version": "kiln-rule-2026.01", "checkpoint_revision": 0}
```

### `GET /routes`
返回已注册路由数组：
```json
{"routes": ["GET /healthz", "GET /routes", "POST /ferrite/calcine/align", "GET /ferrite/checkpoints", "POST /ferrite/shards/retract", "POST /ferrite/rules"]}
```

### `POST /ferrite/calcine/align`
请求体示例：
```json
{
  "batch_key": "lot-20261210-001",
  "chunk_size": 16,
  "cutoff_ts": 1765370000,
  "expected_revision": 0,
  "records": [
    {
      "boat_id": "B-001",
      "kiln_zone": "KZ-B",
      "fired_ts": 1765369900,
      "fe_sr_ratio": 5.89,
      "peak_temp_c": 1244.0,
      "drum_rpm": 1.26,
      "o2_kpa": 20.5,
      "hcj_ka_m": 276.4,
      "boat_mass_kg": 4.8,
      "dopant_grade": "STD",
      "is_padded": false
    }
  ]
}
```
错误语义：
- `400`：请求 JSON 非法或缺少 `batch_key` / `records`。
- `409`：同 `batch_key` 负载哈希冲突（幂等冲突）、`expected_revision` 与当前检查点修订号不匹配（乐观锁冲突），或批次绑定的规则版本与当前检查点生效规则不一致（换版冲突，HTTP 层由系统自动重算时不会外抛）。

并发与换版语义：
- 未携带 `expected_revision` 的并发批次按请求到达（回执）顺序串行入账，终态权重、总权重与残差 MAE 与按相同顺序逐批顺序入账严格一致，不丢批次、不重复校准。
- 同 `batch_key` 断线重试返回原回执（`idempotent_replay=true`），校准仅生效一次。
- 工艺换版后在途旧规则批次不得写入新规则检查点；流水线在提交边界自动按新规则重算（回执字段 `rule_rebased` / `rule_rebase_count`），测量报数不中断。

### `GET /ferrite/checkpoints`
返回当前检查点列表、生效规则摘要与最近批次提交回执。

### `POST /ferrite/shards/retract`
请求体 `{"batch_key": "lot-20261210-001", "reason": "late_kiln_retest"}`，撤回指定已提交批次并回滚检查点。若 `batch_key` 不存在返回 `404`，若已撤回则幂等返回原撤回结果；若该批次绑定的规则版本与当前检查点生效规则不一致（例如换版后撤回旧批），返回 `409` 且检查点保持新规则状态不变。

### `POST /ferrite/rules`
请求体提交新版本规则参数，注册并激活规则后自动使下一次累积清空旧版本缓存，返回新规则版本与 `rule_digest`。

## 3. CLI 规范

- `python3 -m ferrite_coerc_eq demo`：执行多温区演示流水线并打印 JSON 诊断报告。
- `python3 -m ferrite_coerc_eq bench --lots 600 --chunk-size 32`：运行吞吐、P95 时延（毫秒）与 `tracemalloc` 峰值内存（KB）基准测试并输出 JSON。
- `python3 -m ferrite_coerc_eq fault-replay`：执行五态等价与边界异常对抗回放并输出各项核验结果 JSON。
- `python3 -m ferrite_coerc_eq serve --host 0.0.0.0 --port 8080 --db data/ferrite_coerc.db`：启动 HTTP 服务。

## 4. 二期契约扩展预留

- `POST /ferrite/calcine/align` 请求体预留可扩展字段位，用于二期挂载灰度影子规则标识（`shadow_rule_version`）与分片均衡提示。
- `checkpoint_history` 表已持久化完整 `rule_digest` 与 `batch_key` 链路，二期可无破坏升级为分段压缩归档与跨日差异对账视图。
