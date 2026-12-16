# 合规检查（对应 m00695 新要求）

检查时间：2026-12-16。检查对象：成员 1 交付的 V1 数据层、候选集、V1 方法、评测与文档。

## A. 接口 A：processed_checkins / train / val / test.csv 字段冻结

| 要求字段 | 实际字段 | 状态 |
|---|---|---|
| `user_id` | `user_id` | ✅ |
| `hist_sequence` | `hist_sequence`（venue_index 空格串） | ✅ |
| `prediction_time` | `prediction_time` | ✅ |
| `true_location` | `true_location` | ✅ |
| `venue_id` | `venue_id` | ✅ |
| `timestamp` | `timestamp` | ✅ |
| `category_name` | `category_name` | ✅ |
| `lat / lon` | `lat / lon` | ✅ |

实际文件另有辅助列：`user_index, venue_index, split, city, hist_len, hist_times, split_window`。**不删除**，因为 `venue_index`/`hist_times` 是候选集与时间特征复现所需；字段只增不改，不影响读取方。

## B. `true_location` 只用于评价，不作为特征

代码证据：`src/step4_methods.py:48` 仅 `assert np.array_equal(z["true"], sp["true_location"])`；`features()` 不含真值；`iter_instances` 的 `true` 只用于标签 `y` 与排名（第 188/236/302 行）。`src/step3_candidates.py:141` 的 `hit` 仅统计候选召回，不注入。✅

## C. 每个实例的历史：时间升序、全部早于 prediction_time；Train < Val < Test

`outputs/split_check.json`：`hist_order_ok, hist_before_t_ok, train_before_val_ok, val_before_test_ok` 全为 `true`（两城）。历史按真实时间排序，`hist_times` 严格递增。✅

## D. 候选集冻结

候选定义在 v1.0 冻结，v1.1 仅修正热门统计的"同日未来"问题（候选内容极小幅变化），见 `CHANGELOG.md`；定义本身未改。⚠️→✅（已记录）

## E. 指标口径：Recall@5 / Recall@10 / MRR

`src/step5_metrics.py` 计算 R@1/5/10、MRR、候选召回；分母 = 全部实例，未命中候选集按失败计（`np.where(pos>=0, rank<=k, False)`）。额外报告 R@1 与候选召回，不改变主口径。✅

## F. 全组规则：不使用预测时刻之后的信息

发现并修复 1 处：热门统计原 `dday <= day` 会把同日、但晚于 t 的签到计入热度 → 改为严格早于当天。重跑后指标小幅变化（见 CHANGELOG），结论不变。✅

**残留风险（低，需说明）**：① 候选存在性过滤用 `first_ts`（该地点**全量**首次出现时间，含未来）——只排除"预测时刻尚未开业"的地点，属于保守过滤；② 全局热门池为"catalog 热门"而非"历史窗口热门"——静态先验，不使用未来签到；③ 分桶按训练窗口历史长度，不使用未来。均已在 `docs/LEAKAGE_CHECK.md` 注明。

## G. 协作约定

| 要求 | 状态 |
|---|---|
| 先写 `PROJECT_SPEC.md` 冻结接口/字段/划分/候选集/指标 | ✅ 已建（v1.1） |
| `CHANGELOG.md` 记录每次改动 | ✅ 已建 |
| 不重做别人研究 | ✅ 本次只查漏补缺，未改动他组方案 |

## H. V1 的目标定位（**需要老师/组内确认**）

分工要求 V1"只求正确跑通，不追求高准确率，不做复杂模型"。当前 V1 = 11 维特征 + 两阶段 LR + 与 TF 的 RRF 融合，**严格说超出"简单"定位**。
- 若坚持"简单"：可把 V1 简化为单阶段 LR（或直接用 TF 作 V1），增强版作为 V1+ 留给成员 2/3。
- 若接受现状：需在 `PROJECT_SPEC.md` 写明 V1 允许的复杂度上限，避免组内理解不一致。

## 结论

A–G 全部满足；F 的一处真实泄漏已修复；H 是唯一需要人为决定的偏差，不影响正确性。