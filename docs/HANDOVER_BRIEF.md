# 交接说明（可直接发群）

> 成员 1 部分已完成，代码/数据/文档都在仓库根目录。当前版本 **v1.3**：按课程任务书，
> 预测只能使用 `query_time`（最后一条历史签到）及之前的信息，目标签到时间只用于评价。
> 完整说明见 `HANDOVER_README.md` 与 `docs/COURSE_REQUIREMENTS.md`。

## 1. 选题

**基于 Foursquare 时空签到数据的下一地点预测（Next-POI Prediction）**，NYC + TKY 两城。
方法闭环：数据清洗/切分 → 候选集 → 基线 → V1 → 全实例评测 → 泄漏检查。

## 2. 已经做完

- 数据管道：7/1.5/1.5 时间切分（严格无泄漏）、去重、合并 10 分钟同店连签、城市级编号；
  `query_time` 是历史末项；目标时间不进入模型。
- 候选集：在 `query_time` 生成，重复访问 + 空间邻域 + 严格早于查询日的热门，K=300；test 候选召回 **NYC 0.7030 / TKY 0.7636**。
- 基线与 V1：POP / FREQ / REC / TF + V1（11 维特征、两阶段 LR、TF 的 RRF 融合）。
- 结果（test，**全部实例分母**）：合并 TF R@1 0.1388 / R@5 0.3592 / MRR 0.2439；
  V1 **0.1510 / 0.3672 / 0.2526**。V1 的 R@1/MRR 在两城最佳；但 R@5/R@10 上单模型 LR 更强，
  报告中已如实分析这个取舍。
- 消融、分桶（按训练窗口活跃度）、自动接口校验和最小回归测试。

## 3. 直接可用的东西

| 文件 | 内容 | 怎么用 |
|---|---|---|
| `data/final/train.csv.gz` / `val.csv.gz` / `test.csv.gz` | 预测实例，含历史序列/时间 | 成员 2/3 直接读 |
| `data/final/processed_checkins.csv.gz` | 清洗后全量签到 | 需要全量事件/坐标时 |
| `data/final/venues.csv.gz` | venue_index ↔ venue_id/坐标 | 查地点 |
| `outputs/v1_predictions.csv.gz` | test top-10 预测 | case 分析/对照 |
| `outputs/metrics_table.csv` | 全部方法 × 两城 × 窗口 | 报告表格 |
| `outputs/v1_metrics.csv` | 扁平指标 | 图表/接口 |

候选集 NPZ 和 `v1_ranks_*.csv` 体积大、不入库，由 `run_final.sh` / `step3_candidates.py` 生成。

## 4. 怎么跑

```bash
pip install -r requirements.txt
bash run_final.sh                  # 从压缩接口重建全部工作数据并重训/重评
RUN_ABLATION=1 bash run_final.sh   # 额外重跑候选 sweep / 特征消融
```

Windows 可直接用 `.\run_final.ps1`；使用系统 `bash` 时注意不要落到未安装 Python 的 WSL。

干净克隆**不需要原始 Foursquare CSV**；`step0_bootstrap.py` 会从 `data/final/*.csv.gz`
恢复 `data/processed`、`data/splits` 和 `venues`。

## 5. 给成员的接入建议

- **成员 2（序列模型）**：先跑 `step0_bootstrap.py` 和 `step3_candidates.py`，复用同一份候选集
  与全实例分母。历史是 `query_time` 可见的最近 30 条，允许同一秒并列记录；不要读取 `prediction_time`。
- **成员 3（时间维度）**：时段特征已经改为城市本地时区（含夏令时）；
  可以扩展工作日/周末、小时级、节假日。分桶请沿用训练窗口活跃度口径。
- **成员 4（报告/显著性）**：`v1_ranks_*.csv` 可做配对 bootstrap；
  主指标表以 `outputs/metrics_table.csv` 为准；不要混用旧版本的条件口径或目标时间特征数字。

## 6. 仍需注意的点

`tbin` 的 venue×时段先验仍用整个训练窗口估计，对训练窗口内早期实例不是严格逐时刻因果。
候选存在性过滤使用全量 `first_ts`，属于保守排除。详见 `docs/LEAKAGE_CHECK.md` §4。
