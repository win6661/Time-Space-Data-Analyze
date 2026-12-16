# CHANGELOG

记录每个版本"改了什么、为什么改、影响了哪些文件与数字"。由**交付方**维护；接收方只读。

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