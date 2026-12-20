# PROJECT_SPEC（项目规格，全组共同维护）

> 本文件是"谁在什么时候把什么冻结了"的唯一出处。任何接口、字段、划分、候选集、指标口径的改动，必须先改这里 + 记 `CHANGELOG.md`，再由**交付方**改文件，接收方只读。
> 当前版本：**v1.5**（2026-12-19）

## 1. 预测目标

给定用户 u 截至当前时刻的历史签到，预测 u 的下一次签到地点，从候选集中输出 Top-K 排序。
问题类型：**下一地点预测 / Next-POI Recommendation**。数据集：Foursquare 全球签到（NYC + TKY）。

时间语义（v1.3 起冻结）：

- `query_time`：当前查询时刻，定义为该实例**最后一条历史签到的时刻**；
- `prediction_time`：目标下一次签到的真实时刻，只用于时间切分与评价，**不得进入特征、候选生成或排序**；
- 课程任务书只给出“截至当前的历史”，因此不能用目标签到时间做任何预测输入（见 `docs/COURSE_REQUIREMENTS.md`）。

## 2. 数据文件（接口 A：成员 1 → 成员 2，冻结）

| 文件 | 字段 | 说明 |
|---|---|---|
| `data/final/processed_checkins.csv` | `user_id, venue_id, timestamp, lat, lon`（另有 `category_name, city, user_index, venue_index, split_window` 辅助列） | 清洗后全量签到；`timestamp` 为 UTC |
| `data/final/train.csv` | `user_id, hist_sequence, query_time, prediction_time, true_location`（另有 `hist_times, hist_len, split, city`） | 训练实例；`query_time` 是当前可观测时刻，`prediction_time` 只是目标时刻 |
| `data/final/val.csv` | 同上 | 验证实例 |
| `data/final/test.csv` | 同上 | 测试实例 |
| `data/final/venues.csv` | `venue_index, venue_id, lat, lon, n_checkins, city` | 编号与地点映射表（仓库以 `.csv.gz` 分发，由 step0 解压） |

约定（**冻结**，成员 2/3/4 只读）：

1. `true_location` **只用于评价，不得作为特征输入**。
2. 每个实例的历史**全部严格早于** `prediction_time` 且末尾等于 `query_time`，按时间非降序排列；同一用户同一秒的不同地点签到可作为并列历史记录，但不会进入该秒目标的实例历史。Train 时间 < Validation 时间 < Test 时间（实测已校验，见 `outputs/interface_check.json`）。
3. 候选集以 `docs/CANDIDATE_DEFINITION.md` 为准（K=300，三策略，存在性过滤）。
4. 指标口径固定为 **Recall@5、Recall@10、MRR**；可额外报告 Recall@1、候选召回率，但不得改变 R@5/R@10/MRR 的计算方式（分母 = 全部实例，未命中候选集的实例计为失败）。v1.2 修正了 v1.1 代码里误把候选命中实例当分母的问题；`outputs/metrics_table.csv` 的 `n` 即全实例数。

## 3. 时间划分（冻结）

按城市单独做全局时间切分：train 70% / val 15% / test 15%，边界时间戳取自该城市签到的时间分位点。
详见 `docs/SPLIT_REPORT.md`。

## 4. 候选地点（冻结）

K=300：重复访问 ≤150（频次降序，同频次按最近访问时间降序）→ 1.5 km 空间邻域 ≤100（Haversine 距离升序）→ 全局热门补足；所有候选须在 query_time 时刻已存在。热门统计严格使用 query_time 所在自然日之前的完整日期。详见 `docs/CANDIDATE_DEFINITION.md`。

## 5. 指标与评测

- Recall@k（k=5,10）、MRR 为主指标；Recall@1 与候选召回率作辅助。
- 所有方法共用同一候选集、同一实例、同一分母。
- 分桶分析按**训练窗口历史长度**三分位分 cold/warm/hot；计数来自训练窗口，
  阈值取评估集合用户的分位数（仅用于分析，不进入模型/排序）。

### 5.1 方法注册表（v1.5 冻结：单一真源）

`src/method_registry.py` 是**唯一**的方法清单出处。当前 **12 个方法**：

| 组 | 方法 | 说明 |
|---|---|---|
| 基线（成员 1） | `POP` `FREQ` `REC` `TF` | 全局热度 / 个人频次 / 最近访问 / 频次×时段匹配 |
| 成员 1 | `LR` | V1 的单模型阶段 |
| 成员 1 | `V1` | 11 维手工特征 + 两阶段 LR + RRF(LR,TF) |
| 成员 2 | `GRU` `SEQ2` `TRANSFORMER` | GRU / GRU+冷启动回退 / 纯自注意力编码器 |
| 成员 3 | `V2` | 严格因果时间先验（替代非因果 `tbin`） |
| 跨轨 | `STRONG` | 严格因果多方法 RRF 融合 |
| 跨轨 | `HYBRID` | base + FGM 两个 HYBRID 分支的候选级 RRF（每分支为 GRU 用户向量 + 严格因果候选特征 → MLP 重排器） |

规则（**冻结**）：

1. 方法名**不得含下划线**（`_SIDE_FILE_RE` 只接受 `[A-Za-z0-9]+`）。
2. 每个方法写自己的独立排名文件 `outputs/v1_ranks_<方法名小写>_{CITY}_{split}.csv`
   （方法名小写，注册表内大写；`rank_<方法名>` 为排名列）。
3. **方法级闸门**：`rank_<方法名>` 必须在**全部** (city, split) 组合上存在，
   否则整方法从三张表里剔除并打汇总 WARN（不做逐格跳过）。
4. 消费者（`step5_metrics.py`、`tools/check_interface.py`、`plot_figures.py`、
   `step11_significance.py`）**全部从注册表读取方法列表**，不各自硬编码。

### 5.2 显著性检验口径（v1.5 冻结）

- **配对**检验：所有方法在同一批实例上评估，差值 `d_i = metric_a(i) - metric_b(i)`。
- 双检验并行：**Wilcoxon 符号秩**（中位差，主检验）+ **配对 Bootstrap 2000 次**
  （均值差的 95% CI），另报 `d_z` 与 `r_rb` 两个效应量。
- **Holm-Bonferroni** 校正的 family = 一个 (city, split, bucket_kind, bucket, metric) 单元格。
- 超参 / 融合权重 / 方法选择**只在 val 上做**，test 只报一次。
- 结果与结论见 `docs/SIGNIFICANCE.md`。

## 6. 当前版本与改动记录

见 `CHANGELOG.md`。v1.1 起，热门类统计严格只使用"查询时刻之前**完整结束**的日期"；v1.2 修复了指标分母、本地时区、分桶口径、两阶段标准化、候选平局规则和干净克隆不可运行等问题；**v1.3 把所有特征/候选的时间锚从目标时刻改为 `query_time`**；
**v1.5 把 V2 / STRONG / HYBRID 正式并入统一的方法注册表与三张指标表，重算图与接口校验，
把新方法纳入配对显著性检验，并把 `run_final` 接到全链路**（含单元测试 abort 的修复）。

## 7. 各成员边界

| 成员 | 负责 | 只读依赖 |
|---|---|---|
| 成员 1 | 数据审计、清洗、切分、历史序列、候选集、V1、指标、泄漏检查 | 无 |
| 成员 2 | 序列模型（GRU/Transformer） | 接口 A 全部文件 |
| 成员 3 | 时间维度增强、冷启动分析 | 接口 A + `outputs/v1_*` |
| 成员 4 | 显著性检验、最终报告 | 接口 A + 全部 `outputs/` |

跨轨（v1.5 整合）：`STRONG` 与 `HYBRID` 两个方法由 `src/step9_strong.py` 产出，
`V2` 由 `src/step10_causal_time.py` 产出；三者均**不使用 `tbin`**（严格因果特征块），
而 V1 仍保留 `tbin`（历史方法，不篡改）。

## 8. 改动的唯一流程

改 → 更新本文件与 `CHANGELOG.md` → 由交付方重新生成受影响文件 → 通知接收方。
不允许接收方自行修改字段、划分、候选集、指标口径；有疑问先提 issue/群内确认。

## 9. 补充说明（v1.3，2026-12-17，成员 1）

1. **V1 复杂度的偏差说明**：分工文件对成员 1 的 V1 要求是"只求正确跑通，不追求高准确率，不做复杂模型"。当前 V1 实现为 11 维手工特征 + 两阶段 LR + 与 TF 的 RRF 融合，复杂度高于"简单跑通"的最低要求。原因为：数据层与候选集是高阶方法共用的基础，V1 需足够强才能给成员 2/3 提供有意义的对照，且所有增强均基于同一接口 A、未改变字段与口径。该偏差经组内确认后保留，作为 V1 的"实现上限"；若后续需要严格对齐分工，可把 V1 精简为单阶段 LR 或直接用 TF，删减不影响接口与数据。
2. **未来信息处理**：
   - 已于 v1.1 修复并重跑热门统计的"同日未来"问题；v1.2 又修复了候选 sweep/探测脚本中残留的 `<= day`、时段特征使用 UTC、指标误用候选命中子集、分桶使用测试期数据、两阶段硬负样本未标准化等问题。
   - **v1.3 任务契约**：课程任务书要求只根据“截至当前的历史签到”预测下一地点。v1.3 以 `query_time`（最后一条历史签到）作为唯一当前时刻；`prediction_time`（目标签到时间）只用于切分/评价。特征、候选、RRF/TF 都不再读取目标时刻。
   - 残留的低风险先验：① 候选存在性过滤使用地点全量首次出现时间（只会排除尚未出现的候选，不会注入未来特征）；② 全局热门池是数据集合计热门而非滚动窗口；③ `tbin` 的地点-时段先验只用训练窗口估计，对验证/测试合法，但对训练窗口内早期实例不是严格逐时刻因果的。
3. **交付边界**：成员 1 只交付数据层、候选集、V1、评测与文档；序列模型、时间增强、显著性检验与最终报告分别由成员 2/3/4 完成，接收方只读接口 A 文件与 outputs/。
4. **v1.2/v1.3 数字不可混用**：v1.2 修正分母，v1.3 移除目标时刻特征；两个版本的绝对数值均与旧版不可直接比较。自动校验见 `tools/check_interface.py` 和 `outputs/interface_check.json`。
