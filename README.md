# 时空数据分析与挖掘 · 期末大作业

**当前版本**：v1.2（2026-12-17，代码审计修复；详见 [CHANGELOG.md](CHANGELOG.md)）

**选题**：基于时空签到数据的**下一地点预测**（Next-POI Prediction）
**数据**：Foursquare 全球签到数据集（TSMC2014）——纽约（NYC，22.7 万条）+ 东京（TKY，57.4 万条），2012-04 至 2013-02
**小组分工**：成员 1 = 数据管道 + 候选集 + 基线 + V1 方法（本仓库当前状态）

## 30 秒看懂结论

- 全流程数据处理、时间切分、候选集生成、4 个基线 + 本文方法 V1 已跑通，**两个城市**均可复现。
- 候选集（K=300）召回率 **0.7228（NYC）/ 0.7784（TKY）**；v1.2 起所有 Recall@k / MRR 的分母均为**全部测试实例**（真值不在候选集中按失败计）。V1 的 R@1 / R@5 / MRR 在两城均优于最强基线 TF（合并 R@1 0.1623 vs 0.1529，+0.94pt）。
- 只用 `numpy/pandas/matplotlib`（外加时区数据包 `tzdata`），单机 CPU 可跑，全流程约 30–40 分钟。

**test 主结果（Recall@1 / Recall@5 / MRR）**

| 城市 | 最强基线 TF | 本文 V1 |
|---|---|---|
| NYC | 0.1617 / 0.3653 / 0.2593 | **0.1732 / 0.3746 / 0.2688** |
| TKY | 0.1495 / 0.3648 / 0.2533 | **0.1580 / 0.3797 / 0.2625** |
| 合并 | 0.1529 / 0.3650 / 0.2550 | **0.1623 / 0.3783 / 0.2643** |

> 口径说明：`metrics_table.csv` 的 Recall@k / MRR 均为全实例分母；候选召回率单独报告。旧版 v1.1 的数值是在“候选命中实例”上计算的，v1.2 已统一修正，旧数与新数不可直接对比。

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
| 本次 v1.2 修复内容 | [CHANGELOG.md](CHANGELOG.md) |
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
| 干净克隆一键重建 | ✅ v1.2：`run_final.sh` + `step0_bootstrap.py` |
| 300 候选集 | ✅ 召回 0.7228 / 0.7784 |
| 基线 POP/FREQ/REC/TF | ✅ |
| 方法 V1（11 特征 + 两阶段 LR + RRF 融合） | ✅ |
| 指标 / 分桶 / 消融 / 图 | ✅（v1.2 重算） |
| 接口与指标校验 | ✅ `tools/check_interface.py` |
| 成员 2 序列模型、成员 3 时间维度、成员 4 报告 | ⏳ 待接续 |

> 补充说明：V1 实现复杂度、未来信息残留项与交付边界详见 `PROJECT_SPEC.md` 第 9 节、`docs/COMPLIANCE_CHECK.md`。
