# 合规检查（v1.2，可执行）

检查日期：2026-12-17；检查对象：成员 1 的接口 A、候选集、V1、评测与文档。
检查结果来自 `tools/check_interface.py`，原始证据：`outputs/interface_check.json`；
回归测试：`tests/test_core.py`。

## A. 接口 A 字段

| 要求 | 当前文件/字段 | 状态 |
|---|---|---|
| 实例字段 | `user_id, hist_sequence, prediction_time, true_location, hist_times, hist_len, split, city` | ✅ |
| 处理后签到 | `user_id, venue_id, timestamp, lat, lon, category_name, city, user_index, venue_index, split_window` | ✅ |
| 地点映射 | `data/final/venues.csv.gz`（由 `step0_bootstrap.py` 重建为 `venues.csv`） | ✅ |

v1.2 新增 `venues.csv.gz`；字段只增不改。

## B. `true_location` 只用于评价

- `step4_methods.py` 只在标签构造（`ys`/`y`）、排名计算（`_rank_of_true`）和候选命中统计里使用真值；
  `features()` 不读取 `true`。
- 候选生成不插入真值，候选 miss 的 `rank=0` 保留。

## C. 历史与切分

`outputs/interface_check.json` 中三个 split 均为：

- `history_lengths_ok: true`、`history_nondecreasing_ok: true`；
- `history_strictly_before_target_ok: true`；
- train < val < test（两城分别满足）。

修复历史时只改 `hist_sequence/hist_times/hist_len`，没有增删实例：
train 122 / val 43 / test 21 行被修复。`hist_len` 现在是严格早于目标的签到条数（未截断）。

## D. 候选集冻结

- K=300；REPEAT 同频次按最近访问时间；SPATIAL 按 Haversine 距离；POPULAR 严格早于目标自然日。
- v1.2 重新生成两城 train/val/test NPZ；自动检查 6 个 NPZ 的 `true` 对齐、`ptr` 单调和候选数 ≤300，全部通过。
- NPZ 体积大，不随仓库分发；运行 `src/step3_candidates.py` 生成。

## E. 指标口径

- `metrics_table.csv`、`metrics_pooled_test.csv`、`v1_metrics.csv` 的 `Recall@k`/`MRR` 均以全部实例为分母；
  候选 miss 的 rank=0 计失败。
- `tools/check_interface.py` 从 `v1_ranks_*_test.csv` 重算 5 个方法 × 两城的全部指标，与表逐字段相等，全部通过。
- 旧版 `LEAKAGE_CHECK` 的“只在候选命中实例上算”旧口径已删除。

## F. 未来信息

已修复：

1. 候选 sweep/probe 的 `dday <= day`；
2. 时段特征使用 UTC；
3. 指标/分桶使用候选命中子集或测试期活跃度；
4. 历史末项可到达 `prediction_time`（186 行）；
5. 两阶段硬负样本选择改为使用与最终打分一致的标准化。

仍保留并记录在 `docs/LEAKAGE_CHECK.md` §4 的假设：

1. `prediction_time` 是目标签到发生时刻，时间特征使用该时刻；
2. 候选存在性过滤使用全量 `first_ts`（保守排除，不注入特征）；
3. `tbin` 对训练窗口内早期实例不是严格逐时刻因果；
4. 同一用户同一秒可有多条并列签到，历史时间为非降序。

## G. 复现与协作

- 干净克隆复现入口：`run_final.sh` / `run_final.ps1`（均先调用 `step0_bootstrap.py`）；
- 中间文件与压缩接口职责已写入 `HANDOVER_README.md` 和 `data/README.md`；
- 变更记录：`CHANGELOG.md` v1.2；版本规格：`PROJECT_SPEC.md` v1.2。

## H. V1 复杂度定位（仍需要组内确认）

分工要求 V1“只求正确跑通，不追求高准确率，不做复杂模型”。当前 V1 为 11 维特征 + 两阶段 LR + RRF，
复杂度高于最低要求，但所有增强基于同一接口 A、未改变字段与口径。若严格对齐分工，可把 V1
精简为单阶段 LR 或直接用 TF；删减不影响接口与数据。

## 结论

A–G 的可执行硬检查全部通过；F 中列出的协议假设不属于局部代码 bug，需要成员/老师确认后决定
是否重新定义任务。完整报告见 `outputs/interface_check.json`。
