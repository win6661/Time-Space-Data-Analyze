# 时空数据分析与挖掘 · 期末大作业

**当前版本**：v1.5（2026-12-19；2026-12-20 最终 HYBRID 升级为 `RRF(base, FGM)`，合并 test MRR 0.2983。V2 / STRONG / HYBRID 方法注册表、三张指标表、配对显著性检验与 `run_final` 全链路均已接通。详见 [CHANGELOG.md](CHANGELOG.md)）

**课程要求对照**：[docs/COURSE_REQUIREMENTS.md](docs/COURSE_REQUIREMENTS.md)（课程大作业任务书 + 当前实现对照）

**选题**：基于时空签到数据的**下一地点预测**（Next-POI Prediction）
**数据**：Foursquare 全球签到数据集（TSMC2014）——纽约（NYC，22.7 万条）+ 东京（TKY，57.4 万条），2012-04 至 2013-02
**小组分工**：成员 1 = 数据管道 + 候选集 + 基线 + V1 方法；成员 2 = 序列模型（GRU / SEQ2 / TRANSFORMER）；成员 3 = 严格因果时间先验（V2）；成员 4 = 评测、配对显著性检验、图表/复现与总报告；跨轨 = 严格因果多方法 RRF 融合（STRONG）与序列×特征重排器（HYBRID）（成员 2+3 建模、成员 4 整合与评测）

任务口径：`query_time` 是该实例最后一条历史签到的时刻，模型只能使用它及之前的历史；
下一次签到的真实时刻 `prediction_time` 只用于时间切分和评价，不参与特征/候选/排序。

## 30 秒看懂结论

- 全流程数据处理、时间切分、候选集生成、**12 个方法**（4 基线 + LR + V1 + GRU/SEQ2/TRANSFORMER + V2/STRONG/HYBRID）已跑通，**两个城市**均可复现。
- 候选集（K=300）召回率 **0.7030（NYC）/ 0.7636（TKY）**；查询时刻为历史末项 `query_time`，目标签到时间不进入模型。所有 Recall@k / MRR 的分母均为**全部测试实例**（真值不在候选集中按失败计）。
- **HYBRID（base + FGM 两个分支的 RRF 集成）在合并 test 上最强**：R@1 **0.1984** / R@5 **0.4135** / MRR **0.2983**，相对 V1 的 MRR 提升 **+18.1%**，且**配对检验显著**（Δ = +0.0457，95% CI [+0.0443, +0.0471]，Wilcoxon p < 1e−300，Holm 校正后同样显著，两检验一致）。
- **如实说明其边界**：HYBRID 在 cold / warm / hot 三个用户活跃度桶上都显著优于 V1（NYC cold p(Holm)=2.9e−6），但 cold 桶的候选召回仅 0.6182 / 0.6913，冷启动仍是数据层面的硬约束，hot 桶绝对增益仍最大。详见 [docs/SIGNIFICANCE.md](docs/SIGNIFICANCE.md)。
- **V2（严格因果时间先验）相对 V1 统计显著但幅度可忽略**（Δ MRR = 0.0004，d_z = 0.016）；**V2 与 STRONG 在 test 上无法区分**（CI 含 0）。
- 依赖 `numpy/pandas/scipy/torch/matplotlib`（外加时区数据包 `tzdata`），单机 CPU 可跑；见 `requirements.txt`。

**全部 12 个方法的合并 test 指标（Recall@1 / Recall@5 / MRR；来自 `outputs/metrics_pooled_test.csv`，n = 113893）**

| 方法 | R@1 | R@5 | MRR | 说明 |
|---|---|---|---|---|
| **HYBRID** | **0.1984** | **0.4135** | **0.2983** | RRF(base HYBRID, FGM HYBRID)；两分支均为 GRU 用户向量 + 严格因果候选特征 → MLP 重排器 |
| STRONG | 0.1595 | 0.3562 | 0.2530 | 严格因果多方法 RRF 融合 |
| V2 | 0.1508 | 0.3677 | 0.2530 | 严格因果时间先验（替代非因果 `tbin`） |
| V1 | 0.1510 | 0.3672 | 0.2526 | 11 维手工特征 + 两阶段 LR + RRF(LR,TF) |
| LR | 0.1427 | 0.3741 | 0.2498 | 单模型两阶段 LR |
| FREQ | 0.1449 | 0.3626 | 0.2489 | 个人频次基线 |
| TF | 0.1388 | 0.3592 | 0.2439 | 频次×时段匹配基线 |
| TRANSFORMER | 0.1308 | 0.2762 | 0.2030 | R2-B 纯序列自注意力编码器 |
| SEQ2 | 0.1171 | 0.2702 | 0.1927 | GRU + 冷启动地点回退融合 |
| GRU | 0.1115 | 0.2558 | 0.1838 | GRU 序列模型 |
| REC | 0.0603 | 0.2478 | 0.1552 | 最近访问基线 |
| POP | 0.0174 | 0.0620 | 0.0432 | 全局热度基线 |

> 口径说明：`metrics_table.csv` 的 Recall@k / MRR 均为全实例分母；候选召回率（0.7468）单独报告。v1.1 使用候选命中子集分母，v1.2 修复了分母，v1.3 又移除了目标签到时刻特征，因此 v1.1–v1.3 的数值不可直接对比；**v1.5 的全部数字来自本轮重算的 `outputs/`**。

## 快速开始

```bash
pip install -r requirements.txt
bash run_final.sh                  # Git Bash / Linux：重建接口→候选集→训练→评测→指标/显著性/预测/图
RUN_ABLATION=1 bash run_final.sh   # 额外重跑候选集 sweep 与特征消融（更久）
python -m unittest discover -s tests -v
```

Windows PowerShell 可直接运行 `.\run_final.ps1`（参数相同；设置
`$env:RUN_ABLATION="1"` 开启消融）。系统默认的 `bash` 如果是 WSL 且没有安装
Python，请改用 Git Bash 或 PowerShell 脚本；若执行策略阻止脚本，使用
`pwsh -ExecutionPolicy Bypass -File .\run_final.ps1`。

**单元测试不需要任何环境变量**：`python -m unittest discover -s tests` 直接
跑即可全绿。torch 与 scipy 各自带一份 Intel OpenMP 运行时
（`libiomp5md.dll`），同进程加载两份会让解释器 abort（exit 3）；修复方式是
在**任何 torch/scipy 导入之前**设置 `KMP_DUPLICATE_LIB_OK=TRUE`，该设置由
`tests/_openmp_env.py` 完成，并由每个测试模块作为**第一个导入**引入
（回归测试见 `tests/test_openmp_env.py`）。

**可选 FGM**：HYBRID 训练支持 `fgm_eps` 可选开关（默认 0，主结果不变）；
实验版本可通过 `python src/step9_strong.py hybrid --city NYC --fgm-eps 0.2`
启用。开启后会重跑并覆盖 HYBRID 的主输出，建议在独立副本中执行；实验结论见
报告附录 B。类别加权/候选 embedding 的实验脚本与逐次产物不随最终 ZIP 分发。

仓库只分发 `data/final/*.csv.gz`，**不含**原始数据与未压缩 CSV；`run_final.sh` 会先调用 `src/step0_bootstrap.py` 从压缩接口重建 `data/processed`、`data/splits` 和候选集。原始数据下载与放置方式见 `docs/DATA_AUDIT.md`。若从原始 CSV 重建，请先运行 `src/step2_build.py`；`step0`/`run_final` 默认仍以 `data/final/*.csv.gz` 为接口，更新原始数据后需要同步重新压缩 `data/final` 的四个接口表（`tools/pack_outputs.py` 自动打包 `venues.csv`、`v1_predictions*.csv` 与 `hybrid_predictions*.csv`，四个接口表需手动压缩）。

## 文档导航

| 我想… | 看这个 |
|---|---|
| 数据审计（真实数据核对、清洗决策） | [docs/DATA_AUDIT.md](docs/DATA_AUDIT.md) |
| 了解字段含义 / 数据结构 | [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md) |
| 时间切分规则与边界 | [docs/SPLIT_REPORT.md](docs/SPLIT_REPORT.md) |
| 候选集定义（冻结设计） | [docs/CANDIDATE_DEFINITION.md](docs/CANDIDATE_DEFINITION.md) |
| V1 最终报告（交付总览） | [docs/V1_FINAL_REPORT.md](docs/V1_FINAL_REPORT.md) |
| **最终报告（提交用总报告，答辩底稿）** | [docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) |
| **汇报 PPT 与讲稿** | [docs/汇报PPT.pptx](docs/汇报PPT.pptx)、[docs/汇报PPT_讲稿.md](docs/汇报PPT_讲稿.md) |
| 写报告贴方法 | [docs/METHODS.md](docs/METHODS.md)、[docs/METHOD_CARD.md](docs/METHOD_CARD.md) |
| 看实验过程与失败尝试 | [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| 确认有没有数据泄漏 | [docs/LEAKAGE_CHECK.md](docs/LEAKAGE_CHECK.md) |
| **显著性检验（方法、假设、真实结果、如实结论）** | [docs/SIGNIFICANCE.md](docs/SIGNIFICANCE.md) |
| **跨轨方法（STRONG / HYBRID）** | [docs/STRONG_MODEL.md](docs/STRONG_MODEL.md) |
| **严格因果时间先验（V2）** | [docs/TIME_PRIOR.md](docs/TIME_PRIOR.md) |
| 修复与版本记录 | [CHANGELOG.md](CHANGELOG.md) |
| 课程任务书要求对照 | [docs/COURSE_REQUIREMENTS.md](docs/COURSE_REQUIREMENTS.md) |
| 接手继续做 | [HANDOVER_README.md](HANDOVER_README.md) |
| 消融与分桶分析 | [docs/ABLATION_ANALYSIS.md](docs/ABLATION_ANALYSIS.md) |

## 目录

```
data/      raw（可选）→ processed → splits → final（接口文件）
src/       step0 数据引导、step2…step11 顺序脚本、方法注册表、绘图与校验
outputs/   候选集 npz、方法排名、预测、指标、显著性结果、接口检查报告
docs/      方法/数据字典/泄漏检查/显著性/实验记录/图
logs/      运行日志、权重与统计 JSON
```

## 状态

| 模块 | 状态 |
|---|---|
| 数据下载与清洗 | ✅ 两城 |
| 时间切分（70/15/15） | ✅ |
| 干净克隆一键重建 | ✅ 已在 commit f2a00b6 的干净克隆完整重跑：`run_final.ps1` 退出码 0、接口校验 PASS、138 个单测 OK（约 55 分钟，见报告 §11.3） |
| 300 候选集 | ✅ 召回 0.7030 / 0.7636 |
| 基线 POP/FREQ/REC/TF | ✅ |
| 方法 V1（11 特征 + 两阶段 LR + RRF 融合） | ✅ |
| 序列模型 GRU / SEQ2 / TRANSFORMER | ✅ |
| 严格因果时间先验 V2 | ✅ |
| 跨轨 STRONG / HYBRID | ✅ |
| 统一方法注册表（单一真源） | ✅ v1.5：`src/method_registry.py`，12 个方法 |
| 指标表 / 分桶表 / 合并表 | ✅ v1.5 重算（48 / 72 / 12 行） |
| 图 fig3 / fig4 含新方法 | ✅ v1.5 重算 |
| 接口与指标校验 | ✅ `tools/check_interface.py` → `interface check: PASS` |
| 配对显著性检验（含新方法） | ✅ v1.5：41 组方法对、1640 行结果 |
| 单元测试整体可跑 | ✅ v1.5：`python -m unittest discover -s tests` 无需环境变量、全绿 |
| 最终报告、PPT 与讲稿 | ✅ 已完成：`docs/FINAL_REPORT.md`、`docs/汇报PPT.pptx`、`docs/汇报PPT_讲稿.md`（成员姓名/学号待填写） |

> 补充说明：V1 实现复杂度、未来信息残留项与交付边界详见 `PROJECT_SPEC.md` 第 9 节、`docs/COMPLIANCE_CHECK.md`（v1.3 历史快照）。
