# 时空数据分析与挖掘 · 期末大作业

**选题**：基于时空签到数据的**下一地点预测**（Next-POI Prediction）
**数据**：Foursquare 全球签到数据集（TSMC2014）——纽约（NYC，22.7 万条）+ 东京（TKY，57.4 万条），2012-04 至 2013-02
**小组分工**：成员 1 = 数据管道 + 候选集 + 基线 + V1 方法（本仓库当前状态）

## 30 秒看懂结论

- 全流程数据处理、时间切分、候选集生成、4 个基线 + 本文方法 V1 已跑通，**两个城市**均可复现。
- 候选集（K=300）召回率 **0.72（NYC）/ 0.78（TKY）**；V1 在两城的 Recall@1 / Recall@5 / MRR 均优于最强基线 TF（合并 R@1 0.2138 vs 0.2015，+1.14pt）。
- 只用 `numpy/pandas/matplotlib`，单机 CPU 可跑，全流程约 30–40 分钟。

**test 主结果（Recall@1 / Recall@5 / MRR）**

| 城市 | 最强基线 TF | 本文 V1 |
|---|---|---|
| NYC | 0.2271 / 0.5054 / 0.3605 | **0.2400 / 0.5151 / 0.3699** |
| TKY | 0.1924 / 0.4694 / 0.3259 | **0.2045 / 0.4938 / 0.3394** |
| 合并 | 0.2015 / 0.4789 / 0.3350 | **0.2138 / 0.4994 / 0.3474** |

## 快速开始

```bash
pip install numpy pandas matplotlib
cd poi-next-location
bash run_final.sh          # 约 30-40 分钟，产出全部数据/指标/预测
python src/plot_figures.py # 出图到 docs/figures/
```

数据已随仓库放在 `data/raw/`（约 100MB，如体积受限请用 `tools/get_file.py` 重新下载）。

## 文档导航

| 我想… | 看这个 |
|---|---|
| 数据审计（真实数据核对、清洗决策） | [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md) |
| 了解字段含义 / 数据结构 | [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) |
| 时间切分规则与边界 | [docs/SPLIT_REPORT.md](docs/SPLIT_REPORT.md) |
| 候选集定义（冻结设计） | [docs/CANDIDATE_DEFINITION.md](docs/CANDIDATE_DEFINITION.md) |
| V1 最终报告（交付总览） | [docs/V1_FINAL_REPORT.md](docs/V1_FINAL_REPORT.md) |
| 写报告贴方法 | [docs/METHODS.md](docs/METHODS.md)、[docs/METHOD_CARD.md](docs/METHOD_CARD.md) |
| 看实验过程与失败尝试 | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| 确认有没有数据泄漏 | [docs/LEAKAGE_CHECK.md](docs/LEAKAGE_CHECK.md) |
| 接手继续做 | [HANDOVER_README.md](HANDOVER_README.md) |
| 消融与分桶分析 | [docs/ABLATION_ANALYSIS.md](docs/ABLATION_ANALYSIS.md) |

## 目录

```
data/      raw → processed → splits → final（接口文件）
src/       step1…step7 顺序脚本 + 出图
outputs/   候选集 npz、方法排名、预测、指标
docs/      方法/数据字典/泄漏检查/实验记录/图
logs/      运行日志、权重与统计 JSON
```

## 状态

| 模块 | 状态 |
|---|---|
| 数据下载与清洗 | ✅ 两城 |
| 时间切分（70/15/15） | ✅ |
| 300 候选集 | ✅ 召回 0.72 |
| 基线 POP/FREQ/REC/TF | ✅ |
| 方法 V1（11 特征 + 两阶段 LR + RRF 融合） | ✅ |
| 指标 / 分桶 / 消融 / 图 | ✅ |
| 成员 2 序列模型、成员 3 时间维度、成员 4 报告 | ⏳ 待接续 |

> 补充说明：V1 实现复杂度、未来信息残留项与交付边界详见 `PROJECT_SPEC.md` 第 9 节、`docs/COMPLIANCE_CHECK.md`。