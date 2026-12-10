> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 口腔义齿锆块色阶坯料优选微批分片聚合与批不变引擎 (`zirconia_puck_align`)

面向义齿数字化切削排产场景的纯 Python 3.11 标准库后端服务。系统针对多牙弓修复病例与候选氧化锆坯料批次，实现色度明度中心化对齐、多色阶候选排序特征的分片归约、极端透度分值防上下溢加权、切削适配微批梯度更新，以及基于 SQLite WAL 的比色板规则版本账本与检查点回滚。

## 本地快速运行与测试

本项目零第三方依赖，仅需 Python 3.11 标准库即可直接运行全部测试与命令行工具：

```bash
# 运行全部单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接运行
pytest -q

# 运行端到端示范管线（输出 JSON 诊断摘要）
PYTHONPATH=src python3 -m zirconia_puck_align.cli demo

# 运行吞吐、P95 延迟与线性内存占用基准
PYTHONPATH=src python3 -m zirconia_puck_align.cli bench --items 600 --batches 12

# 运行五态等价对拍与故障重放校验
PYTHONPATH=src python3 -m zirconia_puck_align.cli fault-replay

# 启动本地 HTTP 服务（默认 127.0.0.1:8000）
PYTHONPATH=src python3 -m zirconia_puck_align.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与七大业务模块

代码采用单向无环依赖（DAG）组织于 `src/zirconia_puck_align/`，每个领域子包均仅通过 `dto.py` 与 `facade.py` 暴露公共契约，顶层由 `coordinator.py` 编排：

1. `arch_case_loader`：牙弓修复病例与候选锆块坯料批次接入，执行因果时间戳水位截断（拦截未来窗口泄漏）、报废坯料/空位填充零贡献掩码过滤及规范主键排序。
2. `shade_chroma_align`：高基线 CIE L*a*b* 色度明度与透光率特征的锚点中心化标准化，提供并行分片矩合并、零方差钳制、空色阶桶安全保护，以及定点量化的流式全局矩与少见色阶经验贝叶斯方差收缩/池化方差借用（保留本色阶均值，不拉偏色差）。
3. `puck_rank_fold`：基于规范主键的成对补偿树状归约引擎，摘要时按累计全局矩重标准化，确保逐条、微批、合批、乱序、多分片五种执行形态输出严格等价的候选排序聚合结果，并支持迟到破损/报废坯料的幂等撤回。
4. `translucency_gate`：透度与色差漂移异常监测、离群坯料隔离，以及基于最大分值平移的防上下溢指数归一化加权。
5. `milling_score_step`：切削适配排序权重微批梯度累积、全局 L2 范数限幅、学习率衰减调度，以及比色板规则换版/回滚时的代际累加器隔离。
6. `dental_ckpt_ledger`：SQLite WAL 账本，维护 `shade_rule_versions`、`puck_commits`、`milling_checkpoints` 三张核心表，使用 `BEGIN IMMEDIATE` 与乐观锁序列号保障并发安全、批次幂等重放与版本回滚。
7. `puck_equiv_probe`：五态批不变对拍验证器、故障注入重放套件及基于 `tracemalloc` 的 O(N) 流式内存与吞吐压测工具。

## HTTP API 接口说明

服务基于标准库 `http.server.ThreadingHTTPServer` 实现，业务路由统一挂载于 `/api/v1/dental/`：

- `GET /healthz`：健康检查与当前活跃比色板版本状态。
- `GET /routes`：列出全部已注册路由与方法。
- `POST /api/v1/dental/pucks`：提交一批候选锆块坯料记录，完成水位截断、坯料级去重（同一 `case_id`+`puck_id` 只计一次）、报废幂等撤回、全局矩对齐、归约、门控与权重更新，返回批摘要、选坯系数与检查点指纹。
- `GET /api/v1/dental/state`：查询当前活跃规则版本、切削适配权重向量、水位线与最新检查点。
- `GET /api/v1/dental/audit`：查询提交记录、离群隔离数、撤回记录与规则版本变更历史。
- `POST /api/v1/dental/rollback`：在乐观锁保护下切换或回滚活跃比色板规则版本，并自动清空旧版本未提交梯度累加器。

详细设计契约、不变量约束及二期演进扩展点（动态混排微批装箱对齐、双版本灰度影子回滚隔离、自适应离群分片降权与增量对账快照）请参阅 `docs/DESIGN.md` 与 `docs/SPEC.md`。

## 容器化部署（可选）

如需在隔离容器中运行服务（将容器 `8000` 端口映射至宿主机 `18469` 端口）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18469/healthz
```
