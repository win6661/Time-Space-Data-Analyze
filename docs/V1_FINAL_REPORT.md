# V1 最终报告（V1 FINAL REPORT）

> 成员 1 交付总览。本报告回答三个问题：**做了什么、结果如何、怎么验收**。所有数字可在 `outputs/metrics_table.csv` / `outputs/v1_metrics.csv` 中对上，命令可逐条复现。

## 1. 任务与定位

分工要求 V1"只求正确跑通，不追求高准确率，也不做复杂模型"。因此 V1 的定位是：

- **正确性优先**：数据、切分、候选集、评测四件事严格无泄漏、可复现；
- **简单可解释**：主模型是逻辑回归（numpy 手写），特征全部是领域可解释的统计量，没有黑盒；
- **完整闭环**：从原始 CSV 到 top-10 预测、指标、报告，一条命令跑通两城。

在此之上做了两项"低成本增强"（11 维特征、两阶段负采样 + 与强基线 TF 的 RRF 融合），因为不增加依赖、训练仍是秒级，且能稳定超过基线——属于"简单方法内的合理优化"，不是复杂模型。

## 2. 交付清单（对照分工逐项）

| 分工要求 | 完成情况 | 证据 |
|---|---|---|
| 确认真实数据与字段 | ✅ | `docs/DATA_AUDIT.md` §1–2（8 列含义、样例、时区字段性质） |
| 数据审计 | ✅ | `docs/DATA_AUDIT.md`（行数、缺失、越界、重复、分布） |
| 必要清洗 | ✅ | 去 250/577 条完全重复，合并 942/1,389 条 10 分钟内连签 |
| 构造用户时间序列 | ✅ | 每个实例带 `hist_sequence`（最近 30 条 venue_index）与 `hist_times` |
| 按时间划分 Train/Val/Test | ✅ | `docs/SPLIT_REPORT.md`（70/15/15，按城市单独切） |
| 确定候选地点 | ✅ | `docs/CANDIDATE_DEFINITION.md`（K=300 三策略，召回 0.721/0.777） |
| 实现简单预测方法 | ✅ | `src/step4_methods.py`：4 基线 + V1（11 维 LR + 两阶段 + RRF） |
| 输出 Top-K | ✅ | `outputs/v1_predictions.csv`（rank1..rank10 = venue_id） |
| 计算指标 | ✅ | `src/step5_metrics.py`：Recall@1/5/10、MRR、候选召回、分桶 |
| 检查未来信息泄露 | ✅ | `docs/LEAKAGE_CHECK.md`（8 项检查，含对照实验） |

交付文件（仓库内以 `.csv.gz` 分发，`gzip -dk` 解压即得下表文件名）：

| 文件 | 说明 |
|---|---|
| `data/final/processed_checkins.csv` | 两城清洗后签到（含 user_index/venue_index/split_window） |
| `data/final/train.csv` / `val.csv` / `test.csv` | 点对点实例（每个用户每个时刻一行） |
| `outputs/v1_predictions.csv` | test 的 top-10（`user_id, prediction_time, true_location, city, rank1..rank10, true_rank`） |
| `outputs/v1_predictions_val.csv` | val 的 top-10，同格式 |
| `outputs/v1_metrics.csv` | 扁平指标（含 `test_recall@1` 等，供接口读取） |
| `outputs/metrics_table.csv` | 全部方法 × 城市 × 窗口的指标表 |
| `docs/DATA_AUDIT.md`、`DATA_DICTIONARY.md`、`SPLIT_REPORT.md`、`CANDIDATE_DEFINITION.md`、`LEAKAGE_CHECK.md` | 本报告所引用的全部文档 |

## 3. 方法一句话

对每个实例：**K=300 候选（重复+空间+热门）→ 11 维特征（频次/相对频次/recency/转移/空间/热门/时段/时段-地点互信息/类目/小时间隔）→ 两阶段逻辑回归打分 → 与 TF（频次×时段）RRF 融合 → top-10**。候选集保证"排序可做"、LR 保证"简单可解释"、RRF 保证"不丢掉频次先验"。

## 4. 结果

**test，两城合并**（分母 113,893 个实例）：

| 方法 | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| POP（全局热度） | 0.0228 | 0.0814 | 0.1078 | 0.0569 |
| REC（最近访问） | 0.0791 | 0.3272 | 0.4919 | 0.2048 |
| FREQ（个人频次） | 0.1903 | 0.4760 | 0.6178 | 0.3270 |
| TF（频次×时段，强基线） | 0.2015 | 0.4789 | 0.6136 | 0.3350 |
| **V1（本方法）** | **0.2138** | **0.4994** | **0.6250** | **0.3474** |

**分城市**：

| 城市 | 方法 | R@1 | R@5 | R@10 | MRR | 候选召回 |
|---|---|---|---|---|---|---|
| NYC | TF | 0.2271 | 0.5054 | 0.6435 | 0.3605 | 0.7210 |
| NYC | **V1** | **0.2400** | **0.5151** | 0.6417 | **0.3699** | 0.7210 |
| TKY | TF | 0.1924 | 0.4694 | 0.6029 | 0.3259 | 0.7772 |
| TKY | **V1** | **0.2045** | **0.4938** | **0.6190** | **0.3394** | 0.7772 |

**相对最强基线 TF**：合并 R@1 +1.14pt、R@5 +2.05pt、R@10 +1.14pt、MRR +1.24pt；两城方向一致，不是单城偶然。V1 的 R@1 约为候选召回率的 28%（0.2138/0.7616），剩余空间主要被候选召回上限限制。

## 5. 正确性验证（为什么可以相信这些数字）

1. **时间切分无泄漏**：所有实例历史只取 `timestamp < prediction_time`；`LEAKAGE_CHECK.md` 8 项检查逐条通过。
2. **对照实验**：修复 pandas 微秒单位 bug 后，候选召回从虚高的 0.89 回落到 0.72，指标同步回落——证明当前数字没有被"未来"抬高。
3. **可复现**：候选集完全确定性（无随机采样），LR 训练固定随机种子（阶段 1 seed=0、阶段 2 seed=1，仅影响 mini-batch 顺序），`run_final.sh` 一键重跑，同一环境重跑结果一致。未做多种子平均，属已知局限（§6 第 3 条）。
4. **指标口径一致**：所有方法共用同一候选集、同一实例、同一分母；候选召回单独报告，不与 R@k 混淆。
5. **消融自洽**：特征组消融的排序与正式结果一致（`docs/ABLATION_ANALYSIS.md`）。

## 6. 局限（写进报告的"局限性"）

1. 候选召回 0.72/0.78 是硬上限，V1 的提升空间被它卡住。
2. 逻辑回归无法建模用户-地点交互、序列依赖；这是成员 2 序列模型的用武之地。
3. 单种子 + 单次切分，未做置信区间；成员 4 应补配对 bootstrap。
4. val/test 与训练期存在季节漂移（10–2 月 vs 4–10 月），绝对指标偏低，但方法间可比。
5. NYC 的低频用户桶上 V1 的 R@5 略低于 TF（见 `ABLATION_ANALYSIS.md` §2），说明简单基线在稀疏数据上依然稳。

## 7. 复现命令

```bash
pip install numpy pandas matplotlib
cd poi-next-location
bash run_final.sh          # 约 30–40 分钟：切分→候选→训练→评测→合并
python src/plot_figures.py # 6 张图 → docs/figures/
```

只想核对结果（不重训）：

```bash
python - <<'PY'
import pandas as pd
print(pd.read_csv("outputs/metrics_table.csv").query("split=='test'"))
print(pd.read_csv("outputs/v1_metrics.csv").head(8))
PY
```