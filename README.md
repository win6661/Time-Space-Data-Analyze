# 时空数据分析与挖掘 · 期末大作业

**当前版本**：v1.3（2026-12-17；按课程任务书把查询时刻改为 `query_time`，详见 [CHANGELOG.md](CHANGELOG.md)）

**课程要求对照**：[docs/COURSE_REQUIREMENTS.md](docs/COURSE_REQUIREMENTS.md)（课程大作业任务书 + 当前实现对照）

**选题**：基于时空签到数据的**下一地点预测**（Next-POI Prediction）
**数据**：Foursquare 全球签到数据集（TSMC2014）——纽约（NYC，22.7 万条）+ 东京（TKY，57.4 万条），2012-04 至 2013-02
**小组分工**：成员 1 = 数据管道 + 候选集 + 基线 + V1 方法（本仓库当前状态）

任务口径：`query_time` 是该实例最后一条历史签到的时刻，模型只能使用它及之前的历史；
下一次签到的真实时刻 `prediction_time` 只用于时间切分和评价，不参与特征/候选/排序。

## 30 秒看懂结论

- 全流程数据处理、时间切分、候选集生成、4 个基线 + 本文方法 V1 已跑通，**两个城市**均可复现。
- 候选集（K=300）召回率 **0.7030（NYC）/ 0.7636（TKY）**；查询时刻为历史末项 `query_time`，目标签到时间不进入模型。v1.2 起所有 Recall@k / MRR 的分母均为**全部测试实例**（真值不在候选集中按失败计）。
- V1 的 **R@1 与 MRR 在两城均为最佳**（合并 R@1 0.1510 / MRR 0.2526）；但 **R@5 / R@10 上单模型 LR 与 FREQ 仍更强**，这是 v1.3 因果时间锚下需要如实报告的取舍（完整结果见 `docs/V1_FINAL_REPORT.md`）。
- 只用 `numpy/pandas/matplotlib`（外加时区数据包 `tzdata`），单机 CPU 可跑；核心流程约 35 分钟，`RUN_ABLATION=1` 约 45 分钟（实测）。

**V1 与 TF（RRF 融合项）的 test 对照（Recall@1 / Recall@5 / MRR；完整方法表见报告）**

| 城市 | TF（RRF 融合项） | 本文 V1 |
|---|---|---|
| NYC | 0.1400 / 0.3563 / 0.2431 | **0.1550 / 0.3588 / 0.2510** |
| TKY | 0.1383 / 0.3604 / 0.2443 | **0.1494 / 0.3704 / 0.2533** |
| 合并 | 0.1388 / 0.3592 / 0.2439 | **0.1510 / 0.3672 / 0.2526** |

> 口径说明：`metrics_table.csv` 的 Recall@k / MRR 均为全实例分母；候选召回率单独报告。v1.1 使用候选命中子集分母，v1.2 修复了分母，v1.3 又移除了目标签到时刻特征，因此 v1.1、v1.2、v1.3 的数值不可直接对比。

## 快速开始

```bash
pip install -r requirements.txt
bash run_final.sh                  # Git Bash / Linux：重建接口→候选集→训练→评测→指标/预测/图
RUN_ABLATION=1 bash run_final.sh   # 额外重跑候选集 sweep 与特征消融（更久）
python -m unittest discover -s tests -v
```

Windows PowerShell 可直接运行 `.\run_final.ps1`（参数相同；设置
`$env:RUN_ABLATION="1"` 开启消融）。系统默认的 `bash` 如果是 WSL 且没有安装
Python，请改用 Git Bash 或 PowerShell 脚本；若执行策略阻止脚本，使用
`pwsh -ExecutionPolicy Bypass -File .\run_final.ps1`。

仓库只分发 `data/final/*.csv.gz`，**不含**原始数据与未压缩 CSV；`run_final.sh` 会先调用 `src/step0_bootstrap.py` 从压缩接口重建 `data/processed`、`data/splits` 和候选集。原始数据下载与放置方式见 `docs/DATA_AUDIT.md`。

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
| 修复与版本记录 | [CHANGELOG.md](CHANGELOG.md) |
| 课程任务书要求对照 | [docs/COURSE_REQUIREMENTS.md](docs/COURSE_REQUIREMENTS.md) |
| 接手继续做 | [HANDOVER_README.md](HANDOVER_README.md) |
| 消融与分桶分析 | [docs/ABLATION_ANALYSIS.md](docs/ABLATION_ANALYSIS.md) |

## 目录

```
data/      raw（可选）→ processed → splits → final（接口文件）
src/       step0 数据引导、step2…step6 顺序脚本、绘图与校验
outputs/   候选集 npz、方法排名、预测、指标、接口检查报告
docs/      方法/数据字典/泄漏检查/实验记录/图
logs/      运行日志、权重与统计 JSON
```

## 状态

| 模块 | 状态 |
|---|---|
| 数据下载与清洗 | ✅ 两城 |
| 时间切分（70/15/15） | ✅ |
| 干净克隆一键重建 | ✅ v1.3：`run_final.sh` / `run_final.ps1` + `step0_bootstrap.py` |
| 300 候选集 | ✅ 召回 0.7030 / 0.7636 |
| 基线 POP/FREQ/REC/TF | ✅ |
| 方法 V1（11 特征 + 两阶段 LR + RRF 融合） | ✅ |
| 指标 / 分桶 / 消融 / 图 | ✅（v1.3 重算） |
| 接口与指标校验 | ✅ `tools/check_interface.py` |
| 成员 2 序列模型、成员 3 时间维度、成员 4 报告 | ⏳ 待接续 |

> 补充说明：V1 实现复杂度、未来信息残留项与交付边界详见 `PROJECT_SPEC.md` 第 9 节、`docs/COMPLIANCE_CHECK.md`。
