# 交接说明（可直接发群）

> 成员 1 部分已完成，代码/数据/文档都在 `poi-next-location/`。下面按"我们做了什么 → 你们能直接用啥 → 各自的活怎么接"来讲。

## 1. 选题定了

**基于 Foursquare 时空签到数据的下一地点预测（Next-POI Prediction）**，NYC + TKY 两城。选题依据：直接对应课程"时空数据挖掘/轨迹/位置预测"，方法闭环完整（候选集→排序→评测），加分点明确（两城、强基线、消融、泄漏检查、分桶分析）。

## 2. 已经做完的部分（成员 1）

- 数据管道：7/1.5/1.5 时间切分（严格无泄漏）、清洗（去重、合并 10 分钟连签）、城市级编号。
- 候选集：重复访问 + 空间邻域 + 热门，K=300；test 召回 **NYC 0.721 / TKY 0.777**。
- 基线与方法：POP / FREQ / REC / TF 四个基线 + 我们的 V1（11 维特征、两阶段 LR、TF 的 RRF 融合）。
- 结果（test，R@1 / R@5 / MRR，合并两城）：TF 0.2015 / 0.4788 / 0.3349 → **V1 0.2139 / 0.5005 / 0.3475**，两城方向一致。
- 消融：频次是主力，时段特征贡献最大（+2.7pt Top-1），单纯 recency 反而有害；按活跃度分桶里 TKY 全桶提升、NYC 提升集中在高频用户。
- 文档：`docs/METHODS.md`、`docs/EXPERIMENTS.md`、`docs/ABLATION_ANALYSIS.md`、`docs/LEAKAGE_CHECK.md`、`docs/METHOD_CARD.md`、`HANDOVER_README.md`。

## 3. 你们可以直接用的东西（不用重跑模型）

| 文件 | 内容 | 怎么用 |
|---|---|---|
| `data/final/train.csv` / `val.csv` / `test.csv` | 清洗后、带编号的签到，含 `hist_sequence`（历史地点序列） | 成员 2 训练序列模型直接读；列含义见 `docs/DATA_DICTIONARY.md` |
| `outputs/v1_predictions.csv` | 每个 test 实例的 rank1–rank10 预测 venue_id + true_rank | 成员 4 做 case 分析、成员 3 做对比 |
| `outputs/v1_predictions_val.csv` | val 同上 | 成员 2 调参/对齐 |
| `outputs/metrics_table.csv` | 全部方法 × 两城 × val/test 指标 | 报告表格直接用，别手抄数字 |
| `outputs/v1_metrics.csv` | 扁平指标（含候选召回） | 成员 3/4 画图、写"天花板"论述 |

## 4. 给成员 2（序列模型）的建议

1. 读 `src/step4_methods.py` 的 `features()` 和 `city.build()` 看懂实例构造，再写你自己的模型，**复用同一个 `data/cand` 候选集**，保证与 V1 可比。
2. `hist_sequence` 是 venue_index 空格串，直接 `split` 转 int 即可；序列用最近 20 个足够（再长收益很小）。
3. 目标别停在"打败 V1"，要回答"序列模型在哪个桶赢、赢多少"——用 `outputs/metrics_by_bucket.csv` 同样的分桶口径。
4. 坑：pandas 3 的 `datetime64[us]`，时间一律用 `epoch_s()`；别把 test 窗口的历史拼进去（`LEAKAGE_CHECK.md` 有对照）。

## 5. 给成员 3（时间维度）的建议

1. 现有时段特征很粗（3 小时桶 + 时段-地点互信息），可做小时级/工作日-周末/节假日（用 `local_time` 的日期推）——注意 TKY 没有中国节假日概念，别硬套。
2. 方向：时段条件的热门先验、时间衰减的频次（半衰期可调）、"时段 × 类目"交互；用 val 网格调参，test 只报一次。
3. 我们的消融显示 recency 单独有害，做时间衰减时务必和频次联合验证，别只加不减。

## 6. 给成员 4（报告 + 显著性检验）的建议

1. 数字一律从 `outputs/metrics_table.csv` / `v1_metrics.csv` 取；方法章可以直接用 `docs/METHODS.md` + `METHOD_CARD.md`。
2. 显著性：test 实例约 11.4 万，TF vs V1 的 R@1 差 1.24pt，建议做配对 bootstrap（1000 次，按用户重采样）给 95% CI，别只报点估计。
3. 局限性照 `EXPERIMENTS.md` §6 和 `ABLATION_ANALYSIS.md` §3 写（候选召回天花板、逻辑回归无法建模交互、单种子、NYC 低频桶上 V1 的 R@5 略低于 TF）。

## 7. 一句话复现

```bash
pip install numpy pandas matplotlib
cd poi-next-location
bash run_final.sh          # 30-40 分钟，重跑全部数据/指标/预测
python src/plot_figures.py # 6 张图到 docs/figures/
```

有任何接口/口径问题先翻 `HANDOVER_README.md`，还不清楚再来找我。