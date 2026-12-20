# 交接说明（成员 1 → 成员 2/3/4）

> 本文件写给**后面接手的人**。当前版本 **v1.5（2026-12-19；2026-12-20 最终 HYBRID 升级为 RRF(base,FGM)）**：在 v1.3（修过一轮
> 代码审计问题、把预测时间锚改为 `query_time`）的基础上，
> **把 V2 / STRONG / HYBRID 三个新方法并入统一的方法注册表与三张指标表，
> 把新方法纳入配对显著性检验，并把 `run_final` 接到全链路**。
> 目标仍然是：你不需要重新理解整个项目，就能跑起来、拿到数据、知道哪里可以改、哪里不能动。

---

## 0. 一句话说清我们做了什么

用 Foursquare 全球签到数据（NYC 22.7 万条 / TKY 57.4 万条，2012-04 至 2013-02），做**时空数据挖掘中的“下一地点预测”**：给定用户历史和当前时刻，预测他接下来会去哪个 POI。成员 1 完成**数据管道 + 候选集 + 基线 + V1（轻量学习排序）**，并产出后续步骤可直接复用的接口。

## 1. 环境与运行

- Python **3.14**（Windows 11），依赖为 `numpy / pandas / scipy / torch / matplotlib` 和时区数据包 `tzdata`，见仓库根目录 `requirements.txt`。只用 CPU，没有 GPU，也没有 LightGBM。
- 仓库只分发 `data/final/*.csv.gz`；原始数据和未压缩中间文件不入库。
  因此干净克隆的推荐入口是：

```bash
pip install -r requirements.txt
bash run_final.sh                  # 核心流程：引导→候选集→训练→评测→指标/预测→校验→图
RUN_ABLATION=1 bash run_final.sh   # 再重跑候选集 sweep 和特征消融（耗时更久）
```

Windows PowerShell 用 `.\run_final.ps1`；或设置 `$env:RUN_ABLATION="1"` 后运行。
若系统默认 `bash` 是未安装 Python 的 WSL，请改用 Git Bash。
PowerShell 执行策略阻止时可用 `pwsh -ExecutionPolicy Bypass -File .\run_final.ps1`。

- 分步执行（完整命令以 `run_final.sh` / `run_final.ps1` 为准；关键是
  `step7/step8` 的 fit 先于 `step4` fit，`step7/step8` 的 apply 后于 `step4` apply）：

```text
step0 -> step3 -> step7/step8 fit -> step4 fit/apply -> step7/step8 apply
      -> step9 -> step10 -> step5 -> step11 -> merge -> pack -> check_interface -> plot
```

- 只有在拿到原始 Foursquare CSV 时才需要 `python src/step2_build.py NYC` / `TKY`；
  原始数据不是复现当前结果的必要条件。原始下载来源与文件放置方式见 `docs/DATA_AUDIT.md`。
  `step0`/`run_final` 默认读取 `data/final/*.csv.gz`；从原始数据重建后如需更新压缩接口，
  要手动重新压缩 `data/final` 的 `processed_checkins/train/val/test` 四个表
  （`tools/pack_outputs.py` 自动打包 `venues.csv`、`v1_predictions*.csv` 与
  `hybrid_predictions*.csv`；四个接口表需手动压缩）。

## 2. 目录结构

```
├── README.md
├── HANDOVER_README.md
├── PROJECT_SPEC.md
├── CHANGELOG.md
├── run_final.sh
├── run_final.ps1
├── requirements.txt
├── data/
│   ├── raw/                     # 可选；原始 CSV（不入库）
│   ├── processed/               # step0 生成；清洗后数据 + venues_<CITY>.csv（不入库）
│   ├── splits/                  # step0 生成；<CITY>_{train,val,test}.csv（不入库）
│   └── final/                   # 压缩的接口 A
│       ├── {train,val,test}.csv.gz
│       ├── processed_checkins.csv.gz
│       └── venues.csv.gz
├── src/
│   ├── step0_bootstrap.py       # 从 final CSV.GZ 重建工作目录
│   ├── step2_build.py           # 原始数据清洗/编号/切分（有 raw 时）
│   ├── step3_candidates.py      # 冻结候选集 K=300
│   ├── step3b_sweep.py          # 候选规模/策略消融
│   ├── step4_methods.py         # 特征、基线、V1、训练与打分
│   ├── step5_metrics.py         # 全实例口径指标 + 分桶
│   ├── step6_ablation.py        # 特征组消融
│   ├── step7_gru.py             # GRU 序列模型
│   ├── step8_seq2.py            # SEQ2 + TRANSFORMER
│   ├── step9_strong.py          # STRONG + HYBRID
│   ├── step10_causal_time.py    # V2 严格因果时间先验
│   ├── step11_significance.py   # 配对显著性检验
│   ├── method_registry.py       # 12 个方法的单一真源
│   ├── poi_common.py            # 路径 / 时间 / 空间通用工具
│   ├── merge_final.py           # 合并两城接口
│   └── plot_figures.py
├── tools/
│   ├── pack_outputs.py          # 生成仓库跟踪的 .csv.gz 副本
│   ├── check_interface.py       # 输出 outputs/interface_check.json
│   ├── rebuild_histories.py     # 修复旧版历史并补充 query_time
│   ├── get_file.py / download_resume.py
│   └── probe_candidates.py
├── outputs/
│   ├── candidates/              # 候选集 NPZ（体积大，默认不入库；step3 生成）
│   ├── v1_ranks_*.csv           # 各方法同一实例上的排名
│   ├── v1_predictions*.csv.gz
│   ├── v1_metrics.csv
│   └── interface_check.json
├── docs/
└── tests/                       # 单元测试（test_core.py、test_gru.py、test_time_prior.py 等）
```

## 3. 代码地图（改哪里看哪里）

| 文件 | 职责 | 想改什么来这里 |
|---|---|---|
| `src/poi_common.py` | 路径、时间转换、城市时区、Haversine、格网索引 | 时区/单位/通用工具 |
| `src/step0_bootstrap.py` | 从压缩接口重建工作数据 | 新环境初始化 |
| `src/step2_build.py` | 原始清洗、编码、时间切分、严格早于 t 的历史 | 清洗规则、切分比例 |
| `src/step3_candidates.py` | REPEAT/SPATIAL/POPULAR 三层候选，K=300 | 候选规模、半径、召回策略 |
| `src/step4_methods.py` | 特征引擎、POP/FREQ/REC/TF/LR、两阶段训练、RRF | 特征、模型、融合权重 |
| `src/step5_metrics.py` | Recall@k / MRR / 候选召回 / 分桶 | 指标口径 |
| `src/step7_gru.py` | GRU 序列模型（fit/apply/ablate/paired） | 序列模型结构、训练与评估 |
| `src/step8_seq2.py` | SEQ2 冷门兜底 + TRANSFORMER（fit/apply/ablate） | 序列路线融合与自注意力编码器 |
| `src/step9_strong.py` | STRONG（因果 RRF 融合）与 HYBRID（交叉编码器重排） | 跨轨融合与重排器 |
| `src/step10_causal_time.py` | V2 严格因果时间先验特征与消融 | 时间先验、因果计数 |
| `src/step11_significance.py` | 配对 Wilcoxon / Bootstrap / Holm / 效应量 | 显著性检验 |
| `src/method_registry.py` | 12 个方法的单一真源 | 方法注册与表格闸门 |
| `src/merge_final.py` | 两城合并为接口文件 | 输出格式 |
| `tools/check_interface.py` | 可执行合规校验 | 接口验收 |

## 4. 你可以直接用的东西（接口，别自己重造）

1. **`data/final/{train,val,test}.csv.gz`**：每行一个预测实例（`user_id, hist_sequence, query_time, prediction_time, true_location, hist_times, hist_len, city`）。`hist_sequence` 是 `venue_index` 空格分隔的序列（最多 30 个）；`hist_times` 按时间非降序、严格早于 `prediction_time`，末项等于 `query_time`。`prediction_time` 是目标签到时刻，**不是模型输入**。
2. **`data/final/processed_checkins.csv.gz`**：清洗后全量签到；**`data/final/venues.csv.gz`**：`venue_index` ↔ `venue_id`/坐标映射。
3. **`outputs/candidates/<CITY>_<split>.npz`**：`step3_candidates.py` 生成；包含每实例 ≤300 个候选（`cand` 扁平 + `ptr` 指针）。由于体积大，不随仓库分发。
4. **`outputs/v1_predictions.csv.gz`**：V1 的测试集预测（rank1..rank10，真实 `venue_id`）；`v1_predictions_val.csv.gz` 为验证集。
   **`outputs/hybrid_predictions.csv.gz`**：最终方法 HYBRID 的测试集 Top-10 预测
   （列结构同上）；`hybrid_predictions_val.csv.gz` 为验证集。
5. **`outputs/v1_metrics.csv`**：`metric,value` 两列，是约定的指标接口。

读取候选集示例：

```python
import numpy as np, pandas as pd
z = np.load("outputs/candidates/NYC_test.npz")
i = 0
cands = z["cand"][z["ptr"][i]:z["ptr"][i+1]]      # 该实例的候选 venue_index
true  = z["true"][i]
print("候选数", len(cands), "真值是否在候选", true in cands)
```

> **指标口径（v1.2 起）**：Recall@k 和 MRR 的分母是**全部实例**；
> 真值不在候选集中记为失败（rank=0）。候选召回率单独报告。
> 不要再用“只在候选命中实例上算”的旧口径。

## 5. 给后续成员的具体建议

- **成员 2（建模）**：先跑 `step0_bootstrap.py` 和 `step3_candidates.py`，读候选集 NPZ 与
  `data/final/*.csv.gz`。所有方法必须复用同一份候选集、同一批实例和同一分母。
  当前 V1 的时段特征已改为**城市本地时区**（NYC `America/New_York`、TKY `Asia/Tokyo`）。
  序列模型可以直接使用 `hist_sequence`/`hist_times`，但注意历史是 `query_time` 时刻
  可见的全部签到的最近 30 条；不得读取 `prediction_time` 做输入。
- **成员 3（时间维度）**：`CityData` 使用城市 IANA 时区的 56 个 3 小时时段桶；
  旧的 UTC 版时段特征不要再复用。可以扩展工作日/周末、小时级、节假日等，
  但时间先验必须只用训练窗口或 `query_time` 之前的数据。
- **成员 4（评估、显著性、图表/复现与报告）**：`v1_ranks_*.csv` 是配对检验的输入；
  分桶已改为按**训练窗口签到数**三分位，不是测试窗口活跃度。
  指标表 `outputs/metrics_table.csv` 可直接作为报告表格来源。

## 6. 数据集说明

- 数据是 Foursquare 的 **TSMC2014**（Yang et al. 2014 官方发布版），原始 8 列无表头。
  仓库内 `data/final/*.csv.gz` 已携带字段名，是清洗后的接口数据。
- 原始数据可从 `docs/DATA_AUDIT.md` 的来源获取；放入 `data/raw/dataset_TSMC2014_{NYC,TKY}.csv`
  后可运行 `src/step2_build.py`。下载脚本用法为：
  `python tools/get_file.py <out> <expected_size> <url> [<url> ...]`。
- 文件大小（清洗后）：NYC 226,236 行 / TKY 571,737 行。

## 7. 常见坑

1. **pandas ≥ 3 的 datetime64[us]**：统一用 `poi_common.epoch_s()`，不要
   `astype("int64") // 1e9`。
2. **两个城市分别编号/切分**：`user_index`、`venue_index` 只在城市内唯一。
3. **候选集未命中的实例**：`rank=0`，必须在 Recall@k / MRR 的全实例分母中计为失败。
4. **时间特征时区**：统一按城市 IANA 时区换算，不能直接用 UTC 的小时/星期。
5. **目标时间不是输入**：`prediction_time` 只能用于切分/评价；模型的时间锚是
   `query_time`（历史末项）。`hist_len` 是严格早于目标的签到条数（未截断）。
6. **Windows 长任务**：建议用后台任务/前台脚本；内存建议 16GB 以上。
7. **两阶段训练**：第二阶段硬负样本必须用与打分一致的标准化分数筛选。
8. **默认融合权重**：`step4_methods.py` 现在默认 `BLEND_W=1.0`；换权重请在 val 上选，
   test 只报一次。

## 8. 当前状态与后续 TODO

- [x] 数据清洗、编号、时间切分（两城）
- [x] 候选集（K=300，test 召回 NYC 0.7030 / TKY 0.7636）
- [x] 4 个基线 + V1（11 维特征、两阶段 LR、RRF；指标表另列 LR 单模型阶段）
- [x] 成员 2：序列模型 GRU / SEQ2 / TRANSFORMER
- [x] 成员 3：严格因果时间先验 V2
- [x] 跨轨：STRONG（严格因果 RRF 融合）/ HYBRID（序列×特征 MLP 重排器）
- [x] 统一方法注册表（`src/method_registry.py`，**12 个方法**，单一真源）
- [x] 指标 / 分桶 / 合并三张表（v1.5 重算：48 / 72 / 12 行）
- [x] 图 fig3 / fig4（含新方法；v1.5 重算）
- [x] 接口与指标校验（`tools/check_interface.py` → `interface check: PASS`）
- [x] 配对显著性检验（41 组方法对、1640 行；见 `docs/SIGNIFICANCE.md`）
- [x] 干净克隆完整重跑（commit f2a00b6；STRONG/HYBRID/V2 与 train 特征缓存从零生成）+
      接口/指标自动校验 + 单测（`run_final.ps1` 退出码 0，接口 PASS，138 个用例 OK）
- [x] **单元测试整体可跑**：`python -m unittest discover -s tests` 不带任何环境变量、
      退出码 0、全绿（138 个用例）
- [x] 成员 4：最终报告 + PPT（`docs/FINAL_REPORT.md`、`docs/汇报PPT.pptx`、
      `docs/汇报PPT_讲稿.md`；成员姓名/学号待填写）

> 干净克隆验证于 2026-12-20 凌晨完成（12-19 23:50 开始，耗时约 55 分钟）；验证时 LRNB 权重缓存随仓库复用。
> 如需在当前工作区强制重训，删除 `outputs/v1_ranks_*` 与 `outputs/cache/` 后再跑 `run_final`。

### 8.1 v1.5 的关键改动（接手前必读）

1. **方法注册表是唯一真源**：`src/method_registry.py` 的 `EXTRA_METHODS` 决定
   有哪些方法；三张表、接口校验、图、显著性检验**全部**从它读。
   要加方法 = 在注册表加一行 + 写 `outputs/v1_ranks_<方法名>_{CITY}_{split}.csv`。
   **方法名不能含下划线**（`_SIDE_FILE_RE` 只接受 `[A-Za-z0-9]+`）。
2. **方法级闸门**：`rank_<方法名>` 必须在**全部** (city, split) 组合上存在，
   否则整方法从三张表里剔除并打汇总 WARN（不做逐格跳过）。
3. **`step5` 必须排在所有产出排名文件的步骤之后**（step4/7/8/9/10），
   `run_final.sh` / `run_final.ps1` 已按此顺序接线。
4. **单元测试的 OpenMP 陷阱**：torch 与 scipy 各带一份 `libiomp5md.dll`，
   同进程加载两份会让解释器 abort（exit 3）。修复靠
   `tests/_openmp_env.py`（设置 `KMP_DUPLICATE_LIB_OK=TRUE`），
   **每个测试模块都必须把它作为第一个导入**——
   新增测试模块时请照抄这个 shim，否则整个测试会话又会 abort。
   回归测试在 `tests/test_openmp_env.py`。

> 课程任务书要求只根据“截至当前的历史签到”预测下一地点；本版已按此执行。
> 仍可改进的低风险项：`tbin` 的 venue×时段先验只用整个训练窗口估计，
> 对训练窗口内早期实例不是严格逐时刻因果；val/test 中也有少量 `query_time`
> 早于训练窗口结束的实例（数量见报告 §3.4）。V1/LR 不是严格逐时刻因果，
> V2（`full`）/HYBRID/STRONG 不含 `tbin`；详见 `docs/LEAKAGE_CHECK.md`。

---

## 9. 最终提交包

- 路径：`C:\Users\lenovo\Desktop\时空数据分析与挖掘\提交物\coursework_v1.4.zip`
- 构建 commit：`ae02f09`
- 字节数：`69,997,854`（66.76 MB）
- 条目数：`169`
- SHA256：`CFB19CA362C844552EF1BD8ACD4313CA7EAC2D36DEBD0E540D47D74D58AAA47A`
- 独立校验文件：`提交物\coursework_v1.4.sha256.txt`
- 本记录在打包后补写；包内本文件为打包时版本。
