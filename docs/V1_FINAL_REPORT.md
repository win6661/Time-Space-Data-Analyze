# V1 最终报告（V1 FINAL REPORT）

> 版本 **v1.3（2026-12-17）**。本报告回答：**做了什么、结果如何、怎么验收**。
> 所有主指标现在采用 PROJECT_SPEC 规定的**全实例分母**；v1.1 的“候选命中子集”数字已废弃。

## 1. 任务与定位

分工要求 V1“只求正确跑通，不追求高准确率，也不做复杂模型”。因此 V1 的定位是：

- **正确性优先**：数据、切分、候选集、评测四项严格可复现，候选 miss 计为失败；
- **简单可解释**：主模型是逻辑回归（numpy 手写），特征全部是领域可解释的统计量；
- **完整闭环**：从压缩接口恢复工作数据 → 候选集 → 训练 → Top-10 预测 → 指标 → 报告，一条命令跑通两城。

v1.2 修复了 v1.1 的指标分母、UTC/本地时段混用、分桶、候选规则、两阶段负采样和可复现问题；
v1.3 按课程任务书把特征/候选的时间锚从目标签到时刻改为 `query_time`（最后一条历史签到），目标时间只用于切分/评价。详见 `CHANGELOG.md` 和 `docs/COURSE_REQUIREMENTS.md`。

## 2. 交付清单

| 分工要求 | 完成情况 | 证据 |
|---|---|---|
| 数据审计与口径 | ✅ | `docs/DATA_AUDIT.md`、`docs/DATA_DICTIONARY.md` |
| 时间切分 | ✅ | `docs/SPLIT_REPORT.md`、`outputs/interface_check.json` |
| 历史严格早于目标、query_time 对齐 | ✅ | `step2_build.py`、`outputs/interface_check.json` |
| 候选集 K=300 | ✅ | `docs/CANDIDATE_DEFINITION.md`；test 召回 NYC 0.7030 / TKY 0.7636 |
| 4 个基线 + V1 | ✅ | `src/step4_methods.py` |
| Top-K 与指标 | ✅ | `outputs/v1_predictions*.csv.gz`、`outputs/metrics_table.csv` |
| 泄漏检查与自动校验 | ✅ | `docs/LEAKAGE_CHECK.md`、`tools/check_interface.py` |
| 干净克隆复现 | ✅ | `src/step0_bootstrap.py`、`run_final.sh` |

仓库以 `.csv.gz` 分发 `data/final/*`：

| 文件 | 说明 |
|---|---|
| `data/final/processed_checkins.csv.gz` | 两城清洗后签到 |
| `data/final/train.csv.gz` / `val.csv.gz` / `test.csv.gz` | 点对点预测实例 |
| `data/final/venues.csv.gz` | venue_index ↔ venue_id/坐标 |
| `outputs/v1_predictions.csv.gz` | test top-10（venue_id） |
| `outputs/v1_predictions_val.csv.gz` | val top-10 |
| `outputs/v1_metrics.csv` | 扁平指标接口 |
| `outputs/metrics_table.csv` | 全部方法 × 城市 × 窗口 |

候选集 NPZ 和 `v1_ranks_*.csv` 体积较大，不随仓库分发；运行 `run_final.sh` 后生成。

## 3. 方法一句话

对每个实例（查询时刻 `query_time`）：**K=300 候选（重复+空间+热门）→ 11 维特征（频次/相对频次/recency/转移/空间/热门/本地时段/时段-地点互信息/类目/时间间隔）→ 两阶段逻辑回归打分 → 与 TF 做 RRF 融合 → top-10**。

时间特征使用城市 IANA 时区（NYC `America/New_York`、TKY `Asia/Tokyo`），不是 UTC。

## 4. 结果（test，全部实例分母）

**两城合并**（n=113,893）：

| 方法 | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| POP（全局热度） | 0.0174 | 0.0620 | 0.0821 | 0.0432 |
| REC（最近访问） | 0.0603 | 0.2478 | 0.3718 | 0.1552 |
| FREQ（个人频次） | 0.1449 | 0.3626 | 0.4706 | 0.2489 |
| TF（频次×本地时段） | 0.1388 | 0.3592 | 0.4648 | 0.2439 |
| LR（V1 单模型阶段） | 0.1427 | **0.3741** | **0.4780** | 0.2498 |
| **V1（本方法）** | **0.1510** | 0.3672 | 0.4675 | **0.2526** |

**分城市**（test）：

| 城市 | 方法 | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| NYC | FREQ | 0.1454 | 0.3597 | 0.4668 | 0.2478 |
| NYC | TF | 0.1400 | 0.3563 | 0.4608 | 0.2431 |
| NYC | LR | 0.1434 | **0.3626** | **0.4634** | 0.2458 |
| NYC | **V1** | **0.1550** | 0.3588 | 0.4560 | **0.2510** |
| TKY | FREQ | 0.1447 | 0.3637 | 0.4720 | 0.2493 |
| TKY | TF | 0.1383 | 0.3604 | 0.4663 | 0.2443 |
| TKY | LR | 0.1425 | **0.3785** | **0.4837** | 0.2513 |
| TKY | **V1** | **0.1494** | 0.3704 | 0.4719 | **0.2533** |

结论需要分开看：V1 的 **R@1 与 MRR 在两城均为最佳**；但 **R@5 / R@10 上单模型 LR 更强，部分指标 FREQ 也更强**。
这说明因果时间锚下“频次 + 两阶段 LR”是强信号；与 TF 的 RRF 主要改善 R@1/MRR，没有在所有 Top-k 指标上占优。
候选召回率是排序方法的天花板：合并 0.7468；V1 的 R@1 约为候选召回上限的 20%。

## 5. 正确性验证

1. **指标分母**：`step5_metrics.py` 与 val 权重网格均按全实例计算；`tests/test_core.py` 回归测试覆盖 `rank=0` 计失败。
2. **时间切分与历史**：`outputs/interface_check.json` 检查 train < val < test、每条历史均严格早于 prediction_time，`query_time` 等于历史末项且严格早于目标时间。
3. **候选集**：校验 NPZ 的行对齐、`query_time`/目标时间对齐、`ptr` 单调、每实例候选数 ≤300，以及 `true` 与 split 对齐。
4. **时区**：`local_week_bins()` 的纽约/东京、夏令时边界均有单测。
5. **可复现**：`run_final.sh` / `run_final.ps1` 从压缩接口重建所有工作数据，重训两城并重算输出；`tools/check_interface.py` 在流程末尾做硬性验收。
6. **原始数据不可得时**：仍可用 `data/final/*.csv.gz` 完成全部评测；只有从原始签到重建清洗表才需要 `data/raw`。

## 6. 局限

1. 候选召回 0.7030/0.7636（合并 0.7468）是硬上限。
2. 逻辑回归无法建模用户-地点交互与序列依赖，这是成员 2 序列模型的空间。
3. 单阶段特征消融显示纯频次最强；本次因果时间锚下，新增的 recency/本地时段/空间等特征没有稳定 Top-1 增益，最终 V1 的收益主要来自两阶段训练与 RRF。
4. 单种子、单次时间切分，未做配对 bootstrap 置信区间。
5. val/test 与 train 之间存在季节漂移，绝对指标会受影响，但方法间共用同一协议。
6. `tbin` 先验使用整个训练窗口估计；对 val/test 合法，但对训练窗口内早期实例不是严格逐时刻因果的。
7. 同一用户同一秒的不同地点签到会形成并列记录；历史允许同一秒并列，但目标秒自身不会进入历史。

## 7. 复现

```bash
pip install -r requirements.txt
bash run_final.sh                  # Git Bash / Linux
RUN_ABLATION=1 bash run_final.sh   # 额外重跑候选 sweep/特征消融
.\run_final.ps1                    # Windows PowerShell 等价入口
python -m unittest discover -s tests -v
```

只需核对结果时：

```bash
python - <<'PY'
import pandas as pd
print(pd.read_csv("outputs/metrics_table.csv").query("split=='test'"))
print(pd.read_csv("outputs/v1_metrics.csv").head(8))
PY
```
