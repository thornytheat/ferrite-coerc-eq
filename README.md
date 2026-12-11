> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 磁性铁氧体回转预烧窑矫顽力分布微批分片聚合与重排等价（`ferrite_coerc_eq`）

面向磁性铁氧体回转预烧窑分区测磁批次的微批分片聚合与参数对齐引擎。项目仅使用 Python 3.11 标准库，在多窑分区测磁数据分片切分、乱序到达、空舟填充与工艺换版等场景下，保持矫顽力分布统计量与加权岭回归更新系数的确定性一致，并提供 SQLite WAL 检查点回滚与 HTTP / CLI 诊断入口。

## 快速验证与命令行探测

在项目根目录直接运行本机 Python 3.11 全量单元测试（无需额外依赖安装）：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

使用 CLI 子命令运行业务主链路、吞吐内存基准与异常回放对拍：

```bash
PYTHONPATH=src python3 -m ferrite_coerc_eq demo
PYTHONPATH=src python3 -m ferrite_coerc_eq bench --lots 600 --chunk-size 32
PYTHONPATH=src python3 -m ferrite_coerc_eq fault-replay
PYTHONPATH=src python3 -m ferrite_coerc_eq serve --host 127.0.0.1 --port 8080 --db data/ferrite_coerc.db
```

## 业务架构与子包职责

代码位于 `src/ferrite_coerc_eq/`，按有向无环依赖划分为 7 个独立子包，跨包仅通过 `contracts.py` 与 `service.py` 公开接口衔接：

- `calcine_batch`：回转预烧窑分区测磁批次接入、烧成时段截止边界裁剪、空舟/填充槽位掩码标记与规范键微批切分。
- `oxide_norm`：版本化铁锶摩尔比、预烧峰值温、窑筒转速与氧分压特征缩放，支持缺失哨兵隔离、极端量纲稳健映射与零方差保护。
- `hysteresis_sum`：多预烧窑分片确定性归约，基于规范排序、定点缩放整数累加与锚点平移二阶矩合并，保障单条/微批/合批/乱序/分片五态数值一致。
- `magnet_gate`：窑筒结块异常与磁测探头尖峰分片降权拦截、物理边界裁决，同时保留高镧钴掺杂高矫顽力长尾粉料。
- `coercive_grad`：版本锁定的预烧料矫顽力加权岭回归微批梯度累积、工艺换版清空旧态与梯度范数裁剪步进。
- `ferrite_ckpt`：SQLite WAL 持久化检查点，提供预烧规则版本表、批次幂等去重回执、乐观锁冲突检测与迟到窑次撤回回滚。
- `flux_replay`：批前/批后矫顽力残差对账、五态等价对拍验证器与线性吞吐、P95 时延及 `tracemalloc` 峰值内存基准。

详细架构设计与契约说明见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口概览

服务基于标准库 `http.server.ThreadingHTTPServer` 监听 `8080` 端口，提供以下 JSON 端点：

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 服务存活与数据库连通状态 |
| `GET /routes` | 列出当前已注册的 HTTP 端点清单 |
| `POST /ferrite/calcine/align` | 提交分区测磁批次执行分片对齐、门控裁决、梯度步进与检查点持久化 |
| `GET /ferrite/checkpoints` | 查询当前生效预烧规则、检查点修订号与最近提交回执 |
| `POST /ferrite/shards/retract` | 撤回已提交的迟到窑次分片并回滚检查点状态 |
| `POST /ferrite/rules` | 注册并激活新版本预烧工艺规则，隔离旧版累积状态 |

## 可选容器部署

如需通过容器运行 HTTP 服务（默认将宿主机 `18554` 端口映射到容器 `8080`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18554/healthz
docker compose down --remove-orphans
```
