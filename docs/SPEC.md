# 接口与行为规格说明书 (`SPEC.md`)

## 1. 数据契约与不变量规格

| 不变量编号 | 约束说明 | 校验精度 / 容差 | 责任模块 |
| --- | --- | --- | --- |
| INV-01 | 未来时间戳记录（`event_ts > watermark_ts`）严格截断，不计入均值、归约和梯度 | 0 条泄漏 | `arch_case_loader` |
| INV-02 | 报废坯料与空位填充记录严格零贡献，追加任意数量空位不改变有效结果 | 最大差值 `< 1e-12` | `arch_case_loader`, `shade_chroma_align`, `puck_rank_fold` |
| INV-03 | 高基线偏移特征（`1e7`–`1e8`）中心化方差估计无大数相消失真，零方差/空桶无 `NaN`/`Inf` | 相对误差 `< 1e-11` | `shade_chroma_align` |
| INV-04 | 逐条、微批、合批、乱序、多分片五态聚合排序与权重更新数值等价 | 最大差值 `< 1e-12` | `puck_rank_fold`, `milling_score_step`, `puck_equiv_probe` |
| INV-05 | 极端排序分（`[-1500, +1500]`）门控归一化不发生浮点上下溢，有效权重和为 `1.0` | `abs(sum - 1.0) < 1e-12` | `translucency_gate` |
| INV-06 | 迟到破损坯料撤回具备幂等性，撤回后状态等价于从未接入该坯料 | 最大差值 `< 1e-12` | `puck_rank_fold`, `dental_ckpt_ledger` |
| INV-07 | 比色板规则换版与回滚具备乐观锁保护，且彻底隔离旧版本未提交梯度累加器 | 并发冲突必抛异常，旧梯度丢弃 | `milling_score_step`, `dental_ckpt_ledger` |
| INV-08 | 流式处理内存占用随活跃规模呈 O(N) 线性增长，不保留二次历史缓存 | 2N/N 峰值内存比 `< 2.6` | `puck_rank_fold`, `puck_equiv_probe` |

## 2. SQLite WAL 账本表结构

- `shade_rule_versions`:
  - `version_id TEXT PRIMARY KEY`
  - `rule_name TEXT NOT NULL`
  - `temp_scale REAL NOT NULL`
  - `delta_e_limit REAL NOT NULL`
  - `chroma_offset_bias REAL NOT NULL`
  - `lr_base REAL NOT NULL`
  - `is_active INTEGER NOT NULL`
  - `lock_seq INTEGER NOT NULL`
  - `created_at REAL NOT NULL`
- `puck_commits`:
  - `commit_key TEXT PRIMARY KEY`
  - `batch_id TEXT NOT NULL`
  - `rule_version TEXT NOT NULL`
  - `shard_id TEXT NOT NULL`
  - `watermark_ts INTEGER NOT NULL`
  - `active_count INTEGER NOT NULL`
  - `masked_count INTEGER NOT NULL`
  - `fenced_count INTEGER NOT NULL`
  - `quarantined_count INTEGER NOT NULL`
  - `fold_digest TEXT NOT NULL`
  - `status TEXT NOT NULL` (`COMMITTED` / `RETRACTED`)
  - `retracted_by TEXT`
  - `created_at REAL NOT NULL`
- `milling_checkpoints`:
  - `ckpt_id TEXT PRIMARY KEY`
  - `rule_version TEXT NOT NULL`
  - `step_index INTEGER NOT NULL`
  - `lock_seq INTEGER NOT NULL`
  - `weights_json TEXT NOT NULL`
  - `fold_snapshot_json TEXT NOT NULL`
  - `watermark_ts INTEGER NOT NULL`
  - `ckpt_digest TEXT NOT NULL`
  - `created_at REAL NOT NULL`

## 3. CLI 子命令规格

- `python3 -m zirconia_puck_align.cli demo`（别名 `run`）：执行内置多牙弓多色阶锆块优选样本集，输出包含活跃规则版本、五态最大偏差、截断/掩码/隔离计数与检查点摘要的 JSON。
- `python3 -m zirconia_puck_align.cli bench --items 600 --batches 12`：测量吞吐（items/s）、P95 批次延迟（ms）、`tracemalloc` 峰值内存（KiB）及 N 与 2N 内存线性缩放比。
- `python3 -m zirconia_puck_align.cli fault-replay`（别名 `fuzz`）：执行五态等价对拍、并发乐观锁冲突、规则回滚隔离、迟到撤回、高基线与极端分值压测。
- `python3 -m zirconia_puck_align.cli serve --host 0.0.0.0 --port 8000`：启动标准库多线程 HTTP 服务。

## 4. HTTP 响应状态码约定

- `200 OK`：查询、提交或回滚成功。
- `400 Bad Request`：JSON 解析失败或字段校验不通过。
- `404 Not Found`：未注册路由。
- `409 Conflict`：乐观锁版本序列冲突或跨版本非法操作。
