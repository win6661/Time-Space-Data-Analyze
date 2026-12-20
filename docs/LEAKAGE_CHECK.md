# 数据泄漏自查（LEAKAGE CHECK）

> v1.2 更新：修复了指标只算子集、时段特征用 UTC、候选 sweep 保留 `<= day`、分桶用测试期活跃度等合规问题。
> v1.3 更新：按课程任务书要求，全部特征/候选改用 `query_time`（最后一条历史签到），不再使用目标签到的真实时间。
> v2.0 更新（R3 / T3）：新增**方法 V2**（逐实例严格因果的时间先验），把第 7 项拆成 V1（⚠️，不修改）与 V2（✅）两条，并补充 V2 各时间先验的数据窗口说明。V1 的数字与语义**一字未改**，V2 是并列的新方法。
> v2.1 更新（整合轮 / v1.5）：新增**方法 STRONG** 与 **HYBRID** 两条（第 7c / 7d 项），
> 并核对本文件与 v1.5 重算后的共享产物（`outputs/metrics_table.csv`、
> `outputs/metrics_pooled_test.csv`、`outputs/metrics_by_bucket.csv`、
> `outputs/interface_check.json`）一致。

## 1. 检查项清单

| # | 风险点 | 做法 | 状态 |
|---|---|---|---|
| 1 | 随机划分导致未来信息进入训练 | 按城市单独做全局时间切分 70/15/15；实例历史只用目标之前的数据 | ✅ |
| 2 | 历史包含目标秒的签到 | 构造历史用 `timestamp < prediction_time`（`searchsorted(side="left")`）；186 行旧分发数据已修复 | ✅ |
| 3 | 候选集里塞入真值 | 不注入；真值不在候选时 `rank=0`，在 Recall@k/MRR 全实例分母中计失败 | ✅ |
| 4 | 空间候选用了未来地点 | 候选须满足全量最早签到时间 `first_ts ≤ t`；这是保守排除，不注入未来特征 | ⚠️ 已记录 |
| 5 | 热度统计含未来 | v1.1 修复 `dday < day`；v1.2 修复了 sweep/probe 中残留的 `<= day` | ✅ |
| 6 | 用户跨划分重叠 | next-POI 的标准设定（用同一用户历史预测未来）；不是 cold-start 设定，报告中说明 | ✅ |
| 7 | 地点时段先验用了未来（**V1**） | V1 的 `tbin` 只用训练窗口估计；对多数 val/test 合法，但少量实例的 `query_time` 早于训练窗口结束，仍会看到窗口内未来，见 §4 风险 2 | ⚠️ 仍存在（V1 不修改） |
| 7b | 地点时段先验用了未来（**V2**） | V2 的 `tbin_causal` 是**逐实例严格因果**计数：按地点维护时间有序签到数组，用 `searchsorted(query_time, side="left")` 取**严格早于** `query_time` 的计数。训练/val/test 一律严格因果 | ✅ 已消除 |
| 7c | 地点时段先验用了未来（**STRONG**） | STRONG 的融合池只取 `CAUSAL_COLS = range(TBIN_IDX)`（**不含 `tbin` 第 10 列**）；`src/step9_strong.py` 的 `check_no_tbin()` 在每条路线入口处硬断言"tbin 列不得进入本轨"，越界即抛 `AssertionError`。融合权重只在 val 上搜（`cmd_ensemble` 的 stage 1/2/3 全部读 val），test 只跑一次 | ✅ 已消除 |
| 7d | 地点时段先验用了未来（**HYBRID**） | HYBRID 的候选特征块与 STRONG 同源（`CAUSAL_FEATS`，无 `tbin`）；其 GRU 用户向量只编码**截至 `query_time` 的历史序列**，不含目标签到时间；重排器权重在 val 上选、test 只评估一次 | ✅ 已消除 |
| 8 | 在 test 上做选择 | 模型权重、标准化参数、`tbin` 先验、RRF 权重均来自 train/val；test 只评估 | ✅ |
| 9 | 时间单位错乱（pandas 3） | 统一 `epoch_s()`：`datetime64[us]` 不再误当秒；新增单测 | ✅ |
| 10 | 时段特征时区错误 | v1.0/v1.1 用 UTC 却称“本地”；v1.2 按 NYC `America/New_York` / TKY `Asia/Tokyo` 换算，含夏令时 | ✅ |
| 11 | 指标分母错误 | v1.1 在候选命中实例上算 Recall/MRR；v1.2 全部实例计，候选 miss 计失败 | ✅ |
| 12 | 分桶使用未来信息 | v1.1 按 test 窗口实例数分桶；v1.2 按训练窗口签到数三分位 | ✅ |
| 13 | 目标签到时刻泄漏 | v1.2 及以前用 `prediction_time` 计算时段、热度等；v1.3 改用 `query_time`，目标时间只用于切分/评价 | ✅ |
| 14 | V2 小时级先验 `hour24` | 只用 `query_time` **之前**的签到，按**城市本地小时**（0–23）分桶统计；查询小时取 `query_time` 的本地小时 | ✅ |
| 15 | V2 周末先验 `weekend` | 只用 `query_time` **之前**的签到，按本地星期判定周末（周六/周日）；再与"查询时刻是否周末"相乘 | ✅ |
| 16 | V2 7 天滚动热度 `roll7` | 窗口 `(t-7d, t)`，**左开右闭**：`ts == t-7d` 不计入、`ts == t` 不计入 | ✅ |
| 17 | V2 30 天滚动热度 `roll30` | 窗口 `(t-30d, t)`，左开右闭，口径与 `roll7` 一致 | ✅ |
| 18 | V2 节假日先验 `holiday` | 只用 `query_time` **之前**的签到；节假日按**城市本地日期**（不是 UTC）判定，美/日各一份内置清单 | ✅ |
| 19 | V2 与 V1 的统计口径差异 | V1 的时间先验"只用训练窗口"；V2 用"严格早于 `query_time`"，因此 val/test 实例可以合法地用**本窗口内、但早于该实例 `query_time`** 的签到。这是**因果但口径不同**，不是泄漏；对比与归因见 `docs/TIME_PRIOR.md` | ✅ 已澄清 |

## 2. 踩过的坑：pandas 3 的 datetime 精度

**现象**：修复前，候选集召回率虚高；同时用 `astype("int64") // 10**9` 转秒时，
2012 年的数据会被算成 1970 年附近。

**原因**：pandas ≥ 3.0 的 datetime 默认精度从 `ns` 变成 `us`，`astype("int64")`
得到微秒；再除以 `1e9` 就错得离谱，导致“t 之前”的筛选错误。

**修复**（`src/poi_common.py`）：

```python
def epoch_s(series):
    s = pd.Series(series)
    s = s.dt.tz_localize("UTC") if s.dt.tz is None else s.dt.tz_convert("UTC")
    s = s.dt.tz_localize(None)
    return s.to_numpy().astype("datetime64[s]").astype("int64")
```

切分/历史/候选/特征中出现时间比较的地方都走该工具。`tools/probe_candidates.py`
中旧版的 `.astype("int64") // 10**9` 已移除。

## 3. 指标口径（v1.2 冻结）

- `candidate_recall` = 真值出现在候选集内的实例比例（排序标签的天花板）。
- `Recall@k`、`MRR` 的分母是**全部实例**；`rank=0` 的候选 miss 按失败计。
- 不再同时发布“只在候选命中实例上计算”的主指标，避免两套数字混用。
- `tests/test_core.py` 用 `[0,1,2,5,6,11]` 的最小例子锁定了该口径。

## 4. 当前仍存在的风险与假设

1. **候选存在性**：`first_ts` 来自全量数据。它只用于排除“查询时刻尚未出现”的候选，不会注入未来特征，但在线部署时无法知道未来才出现的 venue。属于保守过滤，需在报告中说明。
2. **训练窗口内的 `tbin` 先验（V1 仍存在，V2 已消除）**：
   - **V1（v1.3，仍为 ⚠️）**：`CityData` 用整个训练窗口估计 venue×时段计数；对训练窗口里的早期实例，这部分先验包含其时刻之后的签到。按目标时间切分后，val/test 中也有少量实例的 `query_time` 早于训练窗口结束（NYC val 902/32156、TKY val 2042/84064；NYC test 27/31623、TKY test 41/82270），这些实例同样会看到 `query_time` 之后、训练窗口内的签到。**本轮不修改 V1/LR**，以保持其发布数字可复现；HYBRID、V2（`full`）和 STRONG 不含 `tbin`，最终方法不受影响。
   - **V2（逐实例严格因果，✅）**：`src/step10_causal_time.py` 的 `CausalCounters` 对每个地点维护时间有序签到数组，查询时用 `searchsorted(query_time, side="left")` 取**严格早于** `query_time` 的计数；`hour24` / `weekend` / `roll7` / `roll30` / `holiday` 全部遵循同一条规则（滚动窗口统一为 `(t-W, t)` 左开右闭）。
   - **因此 V1→V2 的总体差值不能直接归因到单一特征**：两者的训练期统计口径不同（V1 = 整训练窗，V2 = 严格早于 `query_time`）。要回答"因果性修复本身值多少"必须看受控消融里的 `v1_replica`（旧 `tbin`）与 `causal_tbin`（新 `tbin_causal`）这一对——两者只差第 10 维的构造方式，其余 10 维、模型、融合完全一致。特征级归因见 `outputs/v2_ablation.csv` 与 `docs/TIME_PRIOR.md`。
3. **并发签到**：同一用户同一秒可能在多个地点签到；当前保留并列记录。历史时间允许非降序并列，但每条历史都严格早于 `prediction_time` 且截止于 `query_time`。
4. **热门池**：v1.1 起按天严格早于查询日累计，不会使用同日未来；但它仍是数据集累计热门，不是滚动窗口中位数。
5. **训练集用户筛选**：`step2_build` 的 `valid_users` 使用整个训练窗口的签到数（≥5）；
   对训练窗口早期实例，用户是否入选依赖其在该窗口后期的签到。这只影响训练集构成，
   不影响 val/test 评价。
6. **分析分桶阈值**：cold/warm/hot 的阈值取测试实例所用用户集合的训练窗口签到数分位数。
   分桶只用于结果分析，不进入模型、特征或排序；所有方法共用同一分桶。
7. **图表展示选择**：`fig_bucket` 按合并 test MRR 选择展示的方法（只影响图展示，
   不参与模型/参数选择；12 个方法的完整指标表均已给出）。

## 5. 给后续成员的提醒

1. 新增特征时，凡涉及全局统计量，明确它使用的是训练窗口、查询时刻之前的累计，还是当前实例 `query_time` 之前的数据，并在报告中写明。禁止读取 `prediction_time` 作输入。
2. 不要在 test 上做任何选择（调超参、选权重、挑模型）；test 只报一次。
3. 改动划分或候选定义后必须重跑候选集和 `tools/check_interface.py`。
4. 连续签到合并（同店 10 分钟内）会改变“下一地点”定义，新方法若采用不同口径不可直接比较。
5. 使用 v1.3 的 `query_time` 口径、本地时区和全实例指标作为基线，不要混用旧版数字。
6. **V2 的时间先验实现位置**：`src/step10_causal_time.py`
   - `CausalCounters`（`advance(t)` / `features(...)`）：逐实例严格因果计数器，语义为"严格早于 `query_time`"（`searchsorted(..., side="left")`）与滚动窗口 `(t-W, t)` 左开右闭；
   - `CityEvents`：全量清洗后的按时间排序签到表 + 本地 3 小时周桶 / 本地小时 / 周末 / 节假日标记；
   - `V2_TIME_FEATS`：`tbin_causal` / `hour24` / `weekend` / `roll7` / `roll30` / `holiday` 的定义；
   - 新增时间先验时**不要**复用 V1 的 `self.vb` / `self.gb`（那是整训练窗口径），也不要改动 `src/step4_methods.py` 的既有 11 维语义（V1 的可复现性依赖它）；V2 的因果先验与 V1 的 `tbin` **并存**，列号分别为 11 与 10。
   - 详细说明、消融与 V1 vs V2 的配对结果见 `docs/TIME_PRIOR.md`。

---

## 5. 与 v1.5 共享产物的一致性核对（整合轮）

本轮（v1.5）把 **V2 / STRONG / HYBRID** 并入统一的方法注册表并重算了共享产物。
下表逐项核对了本文件的断言与磁盘上的实际产物：

| 核对项 | 期望 | 实测 | 结论 |
|---|---|---|---|
| 注册的方法数 | 12（`src/method_registry.py::METHODS`） | 12 | ✅ |
| `metrics_table.csv` 行数 | 12 方法 × 2 城 × 2 split = 48 | 48 | ✅ |
| `metrics_pooled_test.csv` 行数 | 12 | 12 | ✅ |
| `metrics_by_bucket.csv` 行数 | 2 城 × 3 桶 × 12 方法 = 72 | 72 | ✅ |
| 方法级闸门 WARN | 12 个方法在 4 个 (city, split) 组合上齐备 → 无 WARN | 无 WARN | ✅ |
| 候选召回（三方法共享） | NYC test 0.7030 / TKY test 0.7636 / 合并 0.7468 | 0.7030 / 0.7636 / 0.7468 | ✅ |
| 接口校验 | `interface check: PASS` | PASS（`outputs/interface_check.json` 含 12 个方法键） | ✅ |
| V1 的数字**未被篡改** | 合并 test MRR 0.2526 / R@1 0.1510 | 0.2526 / 0.1510 | ✅ |
| POP/FREQ/REC/TF/LR/GRU/SEQ2/TRANSFORMER 的数字未被篡改 | 与 v1.3 一致 | 逐行一致 | ✅ |
| STRONG / HYBRID / V2 不含 `tbin` | `check_no_tbin()` 硬断言 | 通过（否则 step9 抛 AssertionError） | ✅ |
| `prediction_time` 不进入任何新方法 | 无 `prediction_time` 特征 | 新方法的特征块只到 `query_time` | ✅ |

**注册表与排名文件的归属（本轮逐列核对，不凭文件名猜）**：

| 磁盘文件 | 排名列 | 归属方法 | 是否注册 |
|---|---|---|---|
| `outputs/v1_ranks_hybrid_{CITY}_{split}.csv` | `rank_HYBRID` | HYBRID | ✅ 注册 |
| `outputs/v1_ranks_strong_{CITY}_{split}.csv` | `rank_STRONG` | STRONG | ✅ 注册 |
| `outputs/v1_ranks_v2_{CITY}_{split}.csv` | `rank_V2` | V2 | ✅ 注册 |
| `outputs/strong_ranks_pub_{CITY}_{split}.csv` | `rank_STRONGP` | STRONG 的 `--tag pub` 变体（**不是 HYBRID**），且只有 NYC（缺 TKY） | ❌ 不注册（方法级闸门会整方法剔除） |
| `outputs/v1_ranks_distill_{CITY}_{split}.csv` | `rank_DISTILL` | 蒸馏路线中间产物 | ❌ 不注册 |
