# 交接说明（成员 1 → 成员 2/3/4）

> 本文件写给**后面接手的人**（成员 2 建模、成员 3 时间维度、成员 4 评估与报告）。目标是：你不需要重新理解整个项目，就能跑起来、拿到数据、知道哪里可以改、哪里不能动。

---

## 0. 一句话说清我们做了什么

用 Foursquare 全球签到数据（NYC 22.7 万条 / TKY 57.4 万条，2012-04 至 2013-02），做**时空数据挖掘中的"下一地点预测"**：给定用户历史和当前时刻，预测他接下来会去哪个 POI。成员 1 完成了**数据管道 + 候选集 + 基线 + 我们自己的方法 V1（轻量学习排序）**，并产出可直接被后续步骤使用的接口文件。

## 1. 环境与运行

- Python **3.14**（Windows 11），依赖只有 `numpy / pandas / matplotlib`。没有 GPU，没有 LightGBM/Torch，**刻意保持零额外依赖**，保证组内任何人 `pip install numpy pandas matplotlib` 就能复现。
- 全流程脚本都在 `src/`，按编号顺序执行：

```bash
cd poi-next-location
python src/step1_audit.py                 # 数据体检（读 CSV 头部、统计规模）
python src/step2_build.py                 # 清洗 + 用户/地点编号 + 时间切分（约 2 分钟/城）
python src/step3_candidates.py            # 300 候选集（约 25 秒/3 万实例）
python src/step4_methods.py fit NYC 20000 # 训练 LR（约 3 分钟）
python src/step4_methods.py apply NYC val,test 1.0   # 打分（约 4 分钟/城）
python src/step5_metrics.py               # 指标
python src/merge_final.py                 # 合并两城、生成接口文件
python src/plot_figures.py                # 出图（docs/figures/）
```

- 一键复现：`bash run_final.sh`（串行跑完 fit → apply → metrics → merge，约 30~40 分钟）。
- 数据下载脚本：`tools/get_file.py`（自带断点续传，见第 6 节）。

## 2. 目录结构

```
poi-next-location/
├── README.md                  # 项目总览
├── HANDOVER_README.md         # 本文件（交接第一入口）
├── data/
│   ├── raw/                   # 原始 CSV（2 个文件，约 100MB，不入库）
│   ├── processed/             # 清洗后数据 + venues_<CITY>.csv
│   ├── splits/                # <CITY>_{train,val,test}.csv（每行一个预测实例）
│   └── final/                 # 两城合并后的接口文件（成员 2/3/4 直接用）
├── src/                       # 全部代码（见第 3 节）
├── outputs/
│   ├── candidates/            # <CITY>_<split>.npz 候选集（成员 2/3/4 直接用）
│   ├── v1_ranks_*.csv         # 各方法在同一实例上的排名（消融分析用）
│   ├── v1_predictions*.csv    # 最终预测（rank1..rank10）
│   └── v1_metrics.csv         # 接口指标文件
├── docs/                      # 文档与图
│   ├── METHOD_CARD.md         # 1 页方法卡（汇报/写报告直接抄）
│   ├── METHODS.md             # 方法与公式细节
│   ├── EXPERIMENTS.md         # 实验记录（含迭代过程与失败尝试）
│   ├── DATA_DICTIONARY.md     # 字段字典（**最常用**）
│   ├── LEAKAGE_CHECK.md       # 数据泄漏自查 + pandas 3 时间陷阱
│   ├── ABLATION_ANALYSIS.md   # 特征消融 + 分桶分析
│   └── figures/               # 图（PNG）
└── logs/                      # 运行日志、权重 JSON、统计 JSON
```

## 3. 代码地图（改哪里看哪里）

| 文件 | 职责 | 想改什么来这里 |
|---|---|---|
| `src/poi_common.py` | 路径常量、`epoch_s()`（时间转秒，**别绕过它**）、`load_city()`、`json` 读写 | 路径、通用工具 |
| `src/step1_audit.py` | 原始数据体检 | — |
| `src/step2_build.py` | 清洗（去精确重复、合并 10 分钟内同店连签）、`user_index/venue_index` 编码、按时间切分 | 划分比例、清洗规则 |
| `src/step3_candidates.py` | 候选集生成（REPEAT/SPATIAL/POPULAR 三层，K=300） | 候选规模、空间半径、召回策略 |
| `src/step4_methods.py` | `CityData` 特征引擎、5 个方法、两阶段 LR 训练与打分 | 特征、模型、融合权重 |
| `src/step5_metrics.py` | Recall@k / MRR / 分桶指标 | 指标口径 |
| `src/merge_final.py` | 两城合并为接口文件 | 输出格式 |
| `src/plot_figures.py` | 出图 | 图的样式 |

## 4. 你可以直接用的东西（接口，别自己重造）

1. **`data/final/{train,val,test}.csv`**：每行一个预测实例（`user_id, hist_sequence, prediction_time, true_location, hist_times, city`），`hist_sequence` 是 `venue_index` 空格分隔的序列（最多 30 个）。字段细节看 `docs/DATA_DICTIONARY.md`。
2. **`outputs/candidates/<CITY>_<split>.npz`**：每个实例的 ≤300 个候选（`cand` 扁平 + `ptr` 指针）。
3. **`outputs/v1_predictions.csv`**：V1 的预测（rank1..rank10，已是真实 venue_id），可直接作为"上一版系统"对照。
4. **`outputs/v1_metrics.csv`**：`metric,value` 两列，是约定的指标接口。

读取示例（30 秒上手）：

```python
import numpy as np, pandas as pd
z = np.load("outputs/candidates/NYC_test.npz")
i = 0
cands = z["cand"][z["ptr"][i]:z["ptr"][i+1]]      # 该实例的候选 venue_index
true  = z["true"][i]
print("候选数", len(cands), "真值是否在候选", true in cands)
```

## 5. 给后续成员的具体建议

- **成员 2（建模）**：直接读候选集 + 特征引擎；建议在 `step4_methods.py` 里新增一个方法（例如使用 GRU/Transformer 的序列模型），复用 `iter_instances()` 的状态推进逻辑即可，不要重写候选生成。注意候选集已固定，**方法间必须用同一份候选集**才可比。
- **成员 3（时间维度）**：`CityData` 已有 `bins()`（周内 3 小时分箱，56 箱）和 `tbin` 特征；可以扩展成"工作日/周末 × 时段"二维先验、节假日效应、周期性（周/日）傅里叶特征。时段先验只能用训练窗口估计。
- **成员 4（评估与报告）**：`v1_ranks_*.csv` 里有 5 个方法在同一批实例上的排名，可直接做显著性检验（配对 bootstrap / Wilcoxon）和分桶对比；`docs/figures/` 的图可以直接进 PPT。

## 6. 数据集说明（重要）

- 数据是 Foursquare 的 **TSMC2014**（Yang et al. 2014 官方发布版），原始 8 列无表头。我们通过镜像拿到，转换成了 CSV。
- **再次下载**：`python tools/get_file.py <url> <out>`，支持断点续传。若 HTTPS 不通，用镜像的 HTTP 地址（见 `docs/DATA_DICTIONARY.md` 第 1 节）。
- 文件大小：NYC 29.2 MB / 227,427 行；TKY 73.1 MB / 573,702 行。校验：`wc -l data/raw/*.csv`。

## 7. 常见坑（都是我们踩过的）

1. **pandas ≥ 3 的 datetime64[us]**：时间转秒必须用 `epoch_s()`，否则会得到微秒数，把"过去"算成全历史（详见 `LEAKAGE_CHECK.md`）。
2. **两个城市分别 split**：合并后不要跨城市用同一套 user_index/venue_index，编号只在城市内唯一。
3. **候选集里没有真值的实例**：`rank` 记为 0，指标计算时单独统计 `candidate_recall`，不要混进 Recall@k 的分母。
4. **Windows 上跑后台任务**：`nohup ... &` 可用，但关掉会话可能被杀；长任务建议前台跑或分批。
5. **内存**：训练时 `X` 约 580 万 × 11 float32 ≈ 255 MB，标准化会再复制一份，16GB 内存够用；别把 sample 调到 10 万以上。

## 8. 当前状态与后续 TODO

- [x] 数据清洗、编号、时间切分（两城）
- [x] 候选集（K=300，召回约 0.72）
- [x] 4 个基线 + V1（特征 11 维、两阶段 LR、RRF 融合）
- [x] 指标、分桶分析、图、文档
- [ ] 成员 2：序列模型（GRU/Transformer）
- [ ] 成员 3：时间先验增强
- [ ] 成员 4：显著性检验 + 最终报告