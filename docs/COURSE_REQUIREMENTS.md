# 课程大作业要求对照（下一地点推荐）

来源：[期末大作业任务书](https://gaoyucen.github.io/spatiotemporal-data-course/assignments/final-project/index.html)（东北大学《时空数据分析与挖掘》，2026-12-17 查阅）。

> 当前实现版本：**v1.5**（2026-12-19；2026-12-20 最终 HYBRID 升级为 RRF(base,FGM)）。本轮把 **V2 / STRONG / HYBRID** 三个新方法
> 并入统一的方法注册表与三张指标表，重算图与接口校验，把新方法纳入配对显著性检验，
> 并把 `run_final` 接到全链路。

- 截止：**2026-12-22 18:00（北京时间）**
- 形式：每组 4 人，提交一个 **≤100 MB 的 ZIP**，内含代码、PPT 和可选报告
- 选题：下一地点推荐（Next-POI Recommendation）
- 课程不要求复现参考论文，也不要求必须设置对比基线；本仓库仍保留 4 个基线方便分析

## 1. 题目要求与当前实现

任务书要求：

> 给定用户截至当前的历史签到记录，包括访问地点和时间，预测其下一次可能访问的地点，输出候选地点的排序列表。用后续真实访问记录评价推荐结果。

当前实现的对应关系：

| 要求 | 当前实现 |
|---|---|
| 真实公开数据集 | Foursquare TSMC2014（NYC / TKY），清洗后约 80 万条签到，源码与数据说明见 `docs/DATA_AUDIT.md` |
| 输入 | 截至 `query_time` 的历史签到；`query_time` 是该实例最后一条历史签到的时刻 |
| 输出 | K=300 候选集内排序；V1 的 Top-10 示例见 `outputs/v1_predictions*.csv.gz`，最终方法 HYBRID 的 Top-10 见 `outputs/hybrid_predictions*.csv.gz` |
| 不使用未来 | `prediction_time` 是目标签到时间，仅用于切分/评价；不进入特征、排序或候选生成 |
| 后续访问评价 | test 目标为时间上更晚的真实签到；Recall@k/MRR 用全部实例作分母 |
| 候选地点范围 | 冻结 K=300，见 `docs/CANDIDATE_DEFINITION.md` |
| 方法设计与实现 | **12 个方法**：4 基线（POP/FREQ/REC/TF）+ LR + V1（11 维手工特征 + 两阶段 LR + TF 的 RRF 融合）+ 序列模型（GRU/SEQ2/TRANSFORMER）+ 严格因果时间先验（V2）+ 跨轨（STRONG 严格因果 RRF 融合、HYBRID 序列×特征 MLP 重排器）。方法清单的**唯一真源**是 `src/method_registry.py`；见 `docs/METHODS.md`、`docs/STRONG_MODEL.md`、`docs/TIME_PRIOR.md` |
| 结果与分析 | 指标表（48 行）、分桶表（72 行）、合并表（12 行）、**配对显著性检验（41 组方法对 / 1640 行）**、特征消融、候选 sweep、图与限制说明，见 `outputs/`、`docs/SIGNIFICANCE.md` 和 `docs/` |
| 代码与运行说明 | `README.md`、`run_final.sh` / `run_final.ps1`（**一键跑通全链路**）、`requirements.txt`；单元测试 `python -m unittest discover -s tests` 不带任何环境变量即可全绿 |

## 2. 提交材料清单

| 材料 | 状态 | 说明 |
|---|---|---|
| 代码 | 已完成 | 已在干净克隆（commit ae53117，最终 RRF 版本）完整重跑：`run_final.ps1` 退出码 0、接口校验 PASS、138 个单测 OK（约 159 分钟，见报告 §11.3） |
| 运行说明 | 已完成 | `README.md`、`HANDOVER_README.md` |
| 数据获取与处理 | 已完成 | `docs/DATA_AUDIT.md`、`docs/DATA_DICTIONARY.md` |
| PPT | 已完成（成员信息待填） | `docs/汇报PPT.pptx`（18 页）+ `docs/汇报PPT_讲稿.md`；讲清问题、数据、方法、结果与分工 |
| 报告（可选） | 已完成（成员信息待填） | `docs/FINAL_REPORT.md` |
| 成员姓名/学号 | 待小组填写 | 提交问卷时填写 4 人信息 |

## 3. 需要特别守住的口径

1. `prediction_time` 不能作为模型输入。模型在 `query_time` 时刻只能看到截至该时刻（含这条历史签到）的签到。
2. 训练、验证、测试按目标签到时间切分；评价用后续真实签到。
3. 所有方法共用同一候选集、同一批实例、同一全实例分母。
4. 原始 Foursquare 数据不随代码提交；在 `DATA_AUDIT.md` 中给出获取地址与使用范围。
5. 最后打包前核对 ZIP 大小（≤100 MB），PPT/报告与代码中的数字保持一致。
6. **显著性检验必须用配对口径**（同一批实例 → 逐实例差值），并同时报告效应量；
   只报 p 值会把"统计显著"误读成"实际重要"（v1.5 的 V2 vs V1 就是一个反例：
   p < 1e−107 但 d_z 仅 0.016）。见 `docs/SIGNIFICANCE.md`。
7. **结论要如实**：HYBRID 相对 V1 的总体优势显著，但**在 NYC 的 cold 桶上不显著**
   （p(Holm) = 0.597），报告时不能只报总体数字。

## 4. 打包提示（100 MB 限制）

仓库跟踪文件约 **91 MB**（主要是 `data/final/*.csv.gz` 和压缩预测，已含报告、PPT、讲稿与 HYBRID 预测），提交前不要把
`.git/`、`outputs/candidates/*.npz`、`outputs/cache/`、`v1_ranks_*.csv`、`data/raw/`
或日志一起打进 ZIP；它们都可以由 `run_final` 重建。最终提交包用
`git archive --format=zip -o "C:\Users\lenovo\Desktop\时空数据分析与挖掘\提交物\coursework_v1.4.zip" HEAD`
生成（包内报告、PPT、讲稿均已入库），最后核对总大小不超过 **100 MB**。

## 5. 最终提交包记录（打包后补记）

- 路径：`C:\Users\lenovo\Desktop\时空数据分析与挖掘\提交物\coursework_v1.4.zip`
- 构建 commit：`02284f3`
- 字节数：`70,246,791`（66.99 MB）
- 条目数：`169`
- SHA256：`5349F18C608C2F79E009CFF2A16B2CD73EFA55B0E3E84A6D81A82C4AE73ABCE4`
- 独立校验文件：`提交物\coursework_v1.4.sha256.txt`
- 包内容校验：不含 `.git/`、`pdc/`、`outputs/cache/`、`outputs/candidates/*.npz`、
  `data/raw/`、`logs/*.log`、`*.pt`；并按 `.gitattributes` 排除类别加权/候选
  embedding 的探索性实验脚本、结果与日志（`src/exp_hybrid_robustness.py`、
  `docs/EXPERIMENT_ROBUSTNESS.md`、`outputs/exp_hybrid_*`、`logs/exp_hybrid_*`）。
- 说明：本记录在打包后补写，因此该 ZIP 包内的本文件版本不含本记录；
  以包外本文件与 `coursework_v1.4.sha256.txt` 为准。
