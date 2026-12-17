# CHANGELOG

记录每个版本"改了什么、为什么改、影响了哪些文件与数字"。由**交付方**维护；接收方只读。

## v1.3 — 2026-12-17 · 对齐课程 “下一地点推荐” 任务书

**改了什么**

1. **修正预测时刻口径（最重要）**
   - 课程任务书要求：只根据“截至当前的历史签到记录（地点和时间）”预测下一地点。
   - v1.2 及以前把 `prediction_time`（目标签到真实时刻）用于时段、热度、候选生成；这是“知道下一次签到时间”的假设，不符合任务书。
   - v1.3 新增 `query_time` = 该实例最后一条历史签到的时刻；所有特征、候选、排序只使用截至 `query_time` 可见的信息。`prediction_time` 只用于时间切分与评价。
2. **接口更新**
   - `data/final/{train,val,test}.csv(.gz)` 新增 `query_time`；`outputs/candidates/*.npz` 新增 `query_time`，原 `time` 保留为目标时刻。
   - `outputs/v1_predictions*.csv.gz` 新增 `query_time`。
   - 候选生成、`step3b`、`step4`、`step6`、探测脚本都改为按 `query_time` 读取（含最后一条历史签到）。
   - 因接口变化，旧版候选集 NPZ 必须由 `step3_candidates.py` 重新生成。
3. **评测透明化**
   - `step5_metrics.py` 增加 V1 的单模型阶段 `LR` 行；完整表显示 LR 在 R@5/R@10 上强于 V1，V1 主要在 R@1/MRR 上领先。
   - 该取舍已写入 README、报告、方法卡和交接文档；不再把 TF 称为“最强基线”。
4. **重跑**
   - 候选集、两城 V1 权重、val/test 排名、指标、预测、分桶、候选 sweep、特征消融、图全部按 v1.3 重新生成。
   - `step6_ablation.py` 缓存版本升级到 `v3-2026-12`，避免复用 v1.2 特征。
   - 修复候选策略消融图（图 6）的分组筛选：补齐 `freq+spatial`、`freq+popular` 两个策略条。

**v1.3 test 结果（合并两城，n=113,893，全实例分母）**

| 方法 | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| FREQ | 0.1449 | 0.3626 | 0.4706 | 0.2489 |
| TF | 0.1388 | 0.3592 | 0.4648 | 0.2439 |
| LR（V1 单模型阶段） | 0.1427 | **0.3741** | **0.4780** | 0.2498 |
| **V1** | **0.1510** | 0.3672 | 0.4675 | **0.2526** |

候选召回：NYC test 0.7030 / TKY test 0.7636 / 合并 0.7468。

- V1 的 R@1/MRR 在两城最佳；但 R@5/R@10 上单模型 LR 更强，部分指标 FREQ 也更强；不再把 TF 称为“最强基线”。
- 与 v1.2 相比绝对数下降，主因是移除了目标签到时刻特征并改用因果候选，不能解读为模型退化。
- 单阶段特征消融显示纯频次最强；在因果时间锚下，新增 recency/本地时段/空间等特征没有稳定 Top-1 增益，需下一阶段重新设计时序特征。

**文档/任务对照**

- 新增 `docs/COURSE_REQUIREMENTS.md`，逐条对应课程任务书的输入输出、数据、方法和提交要求。
- 文档统一到 v1.3；明确 `prediction_time` 只用于切分/评价。

**接口/结果影响**

- 字段名只新增不改；`query_time` 语义已进入 `PROJECT_SPEC.md` 与 `DATA_DICTIONARY.md`。
- V1 不再是在所有 Top-k 指标上占优的方法；报告已改为按指标拆分结论。
- 仍在文档中记录的残留风险：候选存在性用全量 `first_ts`、`tbin` 训练窗口先验对训练早期实例非严格因果、同一用户同秒并发签到保留并列记录。

## v1.2 — 2026-12-17 · 代码审计修复

**改了什么**

1. **评测分母修正（最重要）**
   - `src/step5_metrics.py`：Recall@k / MRR 改为在**全部实例**上计算，候选未命中（rank=0）按失败计；候选召回率仍单独报告。v1.1 的代码实际在候选命中实例上计算，与 `PROJECT_SPEC` 不一致。
   - `src/step4_methods.py` 的 val 融合权重网格也同步改为全实例口径。
   - 重算 `outputs/metrics_table.csv`、`metrics_by_bucket.csv`、`metrics_pooled_test.csv`、`v1_metrics.csv`、`logs/metrics_summary.json`、`v1_predictions*.csv.gz` 和全部图。
2. **时区修正**
   - `poi_common.local_week_bins()` 新增 NYC `America/New_York` / TKY `Asia/Tokyo` 的本地星期-小时分箱；`CityData` 的 `time`/`tbin`/TF 特征改用本地时段，不再用 UTC 冒充本地时间。
   - `epoch_s()` 改为先归一化到 UTC 再去时区，兼容 pandas 3 的 `datetime64[us]`。
3. **候选集与 sweep 一致性**
   - REPEAT 同频次按“最近访问时间”降序；SPATIAL 改按 Haversine 距离升序。
   - `step3b_sweep.py` 与 `tools/probe_candidates.py` 修复残留的 `dday <= day` 同日未来问题；probe 的时间转换改用 `epoch_s()`。
   - 重新生成两城 train/val/test 候选集、`logs/candidate_sweep_NYC.json`、图 6。
   - 重跑特征组消融并更新 `logs/ablation_*.json`、图 5；`step6_ablation.py` 同时输出全实例与候选命中子集指标。
   - 移除未文档化且已过期的 `outputs/candidates/NYC_test.csv` 全量文本转储；候选集统一以 NPZ + `_sample.csv` 交付。
4. **训练逻辑**
   - 两阶段 LR 的第二阶段硬负样本按标准化后的 stage-1 分数选择，不再用未标准化的 `f @ w`。
   - `BLEND_W` 默认值改为最终采用的 `1.0`。
5. **分桶口径**
   - `step5_metrics.py` 改为按用户的**训练窗口签到数**三分位分桶，不再使用测试期实例数。
6. **历史严格早于目标时刻**
   - `step2_build.py` 用 `np.searchsorted(..., side="left")` 构造严格早于 `prediction_time` 的历史；`hist_len` 记录严格早于目标的签到条数。
   - 新增 `tools/rebuild_histories.py`，修复旧版分发文件中 186 行历史末项到达目标时刻的记录（train 122、val 43、test 21）；保留原实例集合，仅修 `hist_sequence`/`hist_times`/`hist_len`。
7. **可复现与工程化**
   - 新增 `src/step0_bootstrap.py`：从 `data/final/*.csv.gz` 重建 `data/processed`、`data/splits`、`venues_*.csv`；新增 `data/final/venues.csv.gz`。
   - 重写 `run_final.sh`：支持干净克隆；在核心流程中重新训练两城并重算全部指标；`RUN_ABLATION=1` 可额外重跑候选 sweep/特征消融。
   - 新增 Windows 原生 `run_final.ps1`；`.gitattributes` 固定 shell 脚本 LF 并标记压缩文件为二进制。
   - 新增 `tools/pack_outputs.py`、`tools/check_interface.py`、`requirements.txt`（含 Windows 时区数据包 `tzdata`）、`tests/test_core.py`。
8. **文档**
   - README、HANDOVER、PROJECT_SPEC、METHODS、METHOD_CARD、EXPERIMENTS、ABLATION、CANDIDATE_DEFINITION、LEAKAGE_CHECK、COMPLIANCE_CHECK、DATA_DICTIONARY、V1_FINAL_REPORT 等同步到 v1.2。

**新口径下的 test 主结果（合并两城，n=113,893）**

| 方法 | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| POP | 0.0174 | 0.0620 | 0.0821 | 0.0433 |
| REC | 0.0603 | 0.2478 | 0.3719 | 0.1554 |
| FREQ | 0.1449 | 0.3626 | 0.4706 | 0.2491 |
| TF | 0.1529 | 0.3650 | 0.4674 | 0.2550 |
| **V1** | **0.1623** | **0.3783** | **0.4745** | **0.2643** |

候选召回：NYC test 0.7228 / TKY test 0.7784 / 合并 0.7630。相对 v1.1，绝对数下降来自分母修正，不能解读为模型退化。

**接口影响**

- 字段名不变；`hist_times` 的语义修正为“严格早于 prediction_time”，train/val/test 的 hists 有 186 行修复。
- 候选集内容因平局规则/距离排序有极小幅变化；`outputs/candidates/*.npz` 不随仓库分发，需由 `step3_candidates.py` 生成。
- 新增 `data/final/venues.csv.gz`、`outputs/interface_check.json`。

**仍未决定的事项**

- `prediction_time` 当前等于目标下一次签到的发生时刻，模型会使用该时刻做时段/热度特征。若任务要求“下一次签到时间也未知”的严格在线设定，需要重新定义协议并重做特征，不能只靠局部补丁。（**v1.3 已按课程任务书改为 query_time 并重跑，见上**）

## v1.1 — 2026-12-16 · 成员 1

**改了什么**

1. **热门统计改为严格"预测时刻之前"**（合规修复）
   - `src/step3_candidates.py`：候选热门池的累计计数从 `dday <= day` 改为 `dday < day`，即只使用**早于当天**的签到。
   - `src/step4_methods.py`：`pop` 特征的 `cum_day` 同样改为只累计早于当天（此前会把预测时刻同日、但时间在 t 之后的签到算进热度，属于"同日未来信息"）。
   - 原因：全组规则"预测只能使用预测时刻之前的信息"。
2. 重新生成 `outputs/candidates/*`（两城 train/val/test）、重训 `logs/weights_v1_*.json`、重算 `outputs/metrics_table.csv`、`metrics_by_bucket.csv`、`v1_metrics.csv`、`v1_predictions*.csv`。
3. 文档数字同步更新（README、METHODS、METHOD_CARD、EXPERIMENTS、ABLATION_ANALYSIS、V1_FINAL_REPORT、CANDIDATE_DEFINITION、HANDOVER_BRIEF）。
4. 新增 `PROJECT_SPEC.md`、`CHANGELOG.md`、`docs/COMPLIANCE_CHECK.md`。

**数字变化（幅度很小，结论不变）**

| 指标（test，合并） | v1.0 | v1.1 |
|---|---|---|
| 候选召回率 | 0.7618 | 0.7616 |
| TF R@1 / R@5 / R@10 / MRR | 0.2015 / 0.4788 / 0.6135 / 0.3349 | 0.2015 / 0.4789 / 0.6136 / 0.3350 |
| V1 R@1 / R@5 / R@10 / MRR | 0.2139 / 0.5005 / 0.6258 / 0.3475 | 0.2138 / 0.4994 / 0.6250 / 0.3474 |

**接口影响**：接口 A 的**字段、划分、候选集口径均未变化**；仅数值（候选集内容与指标）有极小幅变化。接收方无需改代码，重跑评测即可复现。

**未做**：特征组消融（`outputs/cache/`）未随 v1.1 重跑，`docs/ABLATION_ANALYSIS.md` 的消融数字基于 v1.0 候选集，差异 <0.15pt，文中已注明。

## v1.0 — 2026-12-15 · 成员 1（首次冻结）

- 数据清洗、城市级编号、按时间 70/15/15 划分；点对点实例（历史 ≤30 条）。
- 候选集 K=300（重复/空间/热门）；4 个基线（POP/FREQ/REC/TF）。
- V1：11 维特征 + 两阶段 LR + 与 TF 的 RRF 融合（w=1）。
- 指标：Recall@1/5/10、MRR、候选召回、分桶；文档与图。
- 首次冻结接口 A 与候选集定义。

## 后续（未开始，占位）

- v2 — 成员 2：序列模型（GRU/Transformer）接入接口 A。
- v3 — 成员 3：时间维度增强 / 冷启动分析。
- v4 — 成员 4：配对 bootstrap 显著性检验 + 最终报告。
