# 严格因果的时间先验：方法 V2（R3 / T3 + T4）

> 本文档记录**方法 V2**（`src/step10_causal_time.py`）的动机、因果计数器的数据结构与语义、
> 每个新特征的定义与理由、与 V1 的口径差异、特征组消融、V1 vs V2 的同实例配对结果、局限与复现命令。
>
> 一句话结论：**把 V1 的"整训练窗估计"先验换成"逐实例严格早于 `query_time`"的先验，
> 并补上小时级 / 周末 / 滚动热度 / 节假日四类先验后，V2 在 val 上选出 `full` 变体，
> test MRR 为 NYC 0.2512 / TKY 0.2537 / 合并 0.2530，相对 V1（0.2510 / 0.2533 / 0.2526）
> 提升 +0.0002 / +0.0004 / +0.0004。**提升极小但方向稳定、且在配对符号检验上高度显著**
> （p ≲ 1e-35）——因果性修复本身几乎不改变排序能力，但把"训练期可见未来"这个硬伤消除了。**

---

## 1. 动机：V1 的 `tbin` 残留泄漏

V1 的第 10 维特征 `tbin` 是"地点 × 本地 3 小时周桶"的先验，构造方式（`src/step4_methods.py`）：

```python
tr = proc[proc["ts"] < self.train_end_s]              # 整个训练窗口
b = self.bins_array(tr["ts"].to_numpy())
self.vb = np.zeros((self.V, N_BINS), np.float32)       # 地点 x 桶 的计数
np.add.at(self.vb, (tr["venue_index"], b), 1.0)
self.vb_tot = self.vb.sum(1, keepdims=True)
self.gb = np.bincount(b, minlength=N_BINS).astype(np.float64) + 1.0
self.gb /= self.gb.sum()
# 特征：
pv = (self.vb[cand_i, b] + 0.5) / (self.vb_tot[cand_i, 0] + 28.0)
f[:, 10] = np.log(pv / self.gb[b] + 1e-6)
```

**问题**：这个先验是用**整个训练窗口**一次性估计的。对训练窗口内的早期实例，`self.vb[v, b]`
里含有该实例 `query_time` **之后**发生的签到 —— 训练特征不是严格逐时刻因果的。
按目标时间切分后，val/test 中也有少量实例的 `query_time` 早于训练窗口结束
（NYC val 902/32156、TKY val 2042/84064；NYC test 27/31623、TKY test 41/82270），
它们同样会看到 `query_time` 之后、训练窗口内的签到。因此 V1/LR 的这 4 个子集也不是严格逐时刻因果；
HYBRID、V2（`full`）和 STRONG 不使用 `tbin`，最终方法不受影响
（`docs/LEAKAGE_CHECK.md` 第 7 项 ⚠️ / §4 风险 2）。

**V2 的做法**：把第 10 维换成 `tbin_causal` —— 对每个实例，在**该实例的 `query_time` 之前**
重新统计"地点 × 时段桶"的计数，并给出**同公式、同平滑常数**的对比量：

```
tbin_causal = log( pv_before_t / gb_before_t[b] + 1e-6 )
pv_before_t = (count(v, bin=b, ts < t) + 0.5) / (count(v, *, ts < t) + 28.0)
gb_before_t[b] = (count(*, bin=b, ts < t) + 1) / (count(*, ts < t) + N_BINS)
```

V1 的 `tbin` 与 V2 的 `tbin_causal` **并存**（特征矩阵第 10 列 / 第 11 列），
`src/step4_methods.py` 一行未改 —— V1 的可复现性完全保留。

---

## 2. 因果计数器的数据结构与语义

### 2.1 数据结构（`CityEvents`）

对每个城市，从 `data/processed/processed_{CITY}.csv`（全量清洗后的签到）构建：

| 数组 | 含义 | 规模（NYC / TKY） |
|---|---|---|
| `ts` | 全部签到的 UTC epoch 秒，**全局按时间升序** | 226,236 / 571,737 |
| `venue` | 对应的 `venue_index`（城市内唯一） | 同上 |
| `bin` | 本地 3 小时周桶（`poi_common.local_week_bins`，含夏令时） | 0–55 |
| `hour` | 本地小时 0–23（`CITY_TZ` 换算） | 0–23 |
| `wkend` | 本地星期是否 ≥ 5（周六/周日） | bool |
| `hol` | 本地日期是否公共假日（美/日各一份内置清单） | bool |

时区一律用城市 IANA 时区（NYC `America/New_York`、TKY `Asia/Tokyo`），
本地小时通过 `poi_common.CITY_TZ` + `pandas.tz_convert` 换算，**没有另写 UTC 偏移**。

### 2.2 计数语义（冻结，并由 `tests/test_time_prior.py` 锁定）

| 语义 | 定义 | 锁定方式 |
|---|---|---|
| "严格早于 t" | `np.searchsorted(ts, t, side="left")` → `ts == t` 的签到**不计入** | `StrictBeforeTests` |
| 同秒的其他地点 | 同样**不计入**（保守且一致的口径：`side="left"` 把整秒排除） | `test_same_second_at_another_venue_is_also_excluded` |
| 滚动窗口 `(t-W, t)` | **左开右闭**：`ts == t-W` 不计入、`ts == t` 不计入、`ts == t-W+1` 计入 | `RollingWindowTests` |
| 节假日 | 按**城市本地日期**判定（不是 UTC） | `TimeAttributeTests` |
| 全局先验 | `gb_before_t[b] = (count(*, bin=b, ts<t) + 1) / (count(*, ts<t) + N_BINS)`，与 V1 的 `+1` 平滑后归一化同构 | `test_global_prior_is_the_causal_bin_distribution` |
| 因果性 | 在 t 处加入**未来**签到，t 处的特征值**一字不变** | `test_features_are_invariant_to_future_events` |
| 特征公式 | 6 个新特征逐项与**暴力实现**对拍（浮点 1e-5） | `test_all_six_features_match_bruteforce` |

### 2.3 实现：`CausalCounters`（单调指针）

朴素实现需要每个实例对 ~300 个候选各做一次 `searchsorted`，量级是
`O(instances × candidates × log V)`。本实现改为：

* 全部事件按时间排序存成一个数组；
* 实例按 `query_time` **递增**访问；
* 计数器用单调指针推进 —— 一个"高水位"指针 `p_hi`（`ts < t`）与两个"低水位"指针
  `p_le[7]` / `p_le[30]`（`ts <= t-W`），每类计数一次向量化地批量累加。

于是**计数语义与逐候选 `searchsorted` 完全等价**
（`tests/test_time_prior.py::test_matches_searchsorted_left` 逐时刻对比了两种实现），
但复杂度降到 `O(events + candidates)`。
滚动窗口计数由两个水位之差得到：`rollW(v, t) = count(v, ts<t) − count(v, ts ≤ t−W)`，
天然满足左开右闭。

**实测性能**（Windows 11 / Python 3.14 / numpy 2.4）：

| 城市 | 规模 | 基础特征（V1 11 维） | 因果先验（6 维） |
|---|---|---|---|
| NYC | train 20,000 实例 / 5,759,435 行 | 31.8 s | 24.4 s |
| NYC | val 32,156 实例 / 9,581,016 行 | 46.2 s | 13.7 s |
| NYC | test 31,623 实例 / 9,456,046 行 | 16.4 s | 5.4 s |
| TKY | train 20,000 实例 / 5,900,706 行 | 12.8 s | 7.6 s |
| TKY | val 84,064 实例 / 25,199,615 行 | 37.6 s | 16.6 s |
| TKY | test 82,270 实例 / 24,672,712 行 | 36.2 s | 15.0 s |

端到端（建缓存 + 7 个消融变体 + 训练 + 写 4 个排名文件）：
**NYC 178 s / TKY 169 s**（缓存命中时）；单变体训练+评估 **13–23 s**
（远低于 30 分钟上限，因此**没有降采样**，`n_train_used` 全部为 20,000，与 V1 的 `sample=20000` 对齐）。

特征矩阵按 `(city, split)` 缓存到 `outputs/cache/v2/v2-causal-2026-12/`（`float32` memmap），
消融的 7 个变体**复用同一份特征矩阵**，只换用哪些列 —— 这是消融能便宜的关键。

---

## 3. V2 的特征清单

前 10 维与 V1 **完全一致**（`freq, rec, trans, spatial, pop, time, cat, share, top1, hg`），
第 10 维换为 `tbin_causal`，另加 5 个新先验（正式 V2 = `full`，共 16 维）。

| # | 特征名 | 定义 | **为什么加它** |
|---|---|---|---|
| 0–9 | V1 的前 10 维 | 语义一字未改 | 与 V1 可比，隔离"只换第 10 维"这一个变量 |
| 10 | `tbin_causal` | `log(pv_before_t / gb_before_t[b] + 1e-6)`，其中 `pv_before_t = (count(v, bin=b, ts<t) + 0.5) / (count(v, *, ts<t) + 28.0)` | **修掉已知泄漏**；与 V1 的 `tbin` 同公式同平滑常数，构成受控对照 |
| 11 | `hour24` | `log(pv24 / gb_hour_before_t[h] + 1e-6)`，`pv24 = (count(v, local-hour=h, ts<t) + 0.5) / (count(v, *, ts<t) + 24.0)`，`h` = `query_time` 的本地小时 | V1 只有 3 小时周桶且非因果；小时级更能刻画"这个地点一天中的活跃时段"（午市 / 夜店 / 早班通勤） |
| 12 | `weekend` | `(count(v, 周末, ts<t) / count(v, *, ts<t)) − (全局周末占比 before t)`，再乘以"查询时刻是否周末" | 周末与工作日的出行结构不同（购物/娱乐 vs 通勤/办公）；用"比例差"而非"比例"以剔除全局节律 |
| 13 | `roll7` | `log1p(count(v, ts ∈ (t−7d, t)))` | 捕捉**近期**地点热度；V1 的 `pop` 是全期累计，对新潮/衰落地点不敏感 |
| 14 | `roll30` | `log1p(count(v, ts ∈ (t−30d, t)))` | 更平滑的近期热度，降低 7 天窗口的稀疏噪声 |
| 15 | `holiday` | `(count(v, 节假日, ts<t) / count(v, *, ts<t)) − (全局节假日占比 before t)`，再乘以"查询时刻是否节假日" | 节假日出行结构与工作日差异明显（景区/交通枢纽）；用"比例差"剔除全局节律 |

**取舍说明**：本轮 **全部 6 个新特征都纳入了**（含 `holiday` 与 `roll30`），没有降级。
`holiday` 用的是内置的小型节假日清单（美国联邦假日 20 天 / 日本国民祝日 39 天，含 `国民の休日`
与 `振替休日`），**没有新增任何依赖**；局限见 §7。

### 3.1 与 V1 的口径差异（关键，必须讲清）

| | V1 的 `tbin` | V2 的 `tbin_causal` |
|---|---|---|
| 统计窗口 | **整个训练窗口**（`ts < train_end_s`） | **严格早于该实例的 `query_time`** |
| 训练期实例 | ❌ 非因果（含窗口内未来） | ✅ 严格因果 |
| val/test 实例 | ✅ 合法（训练窗整体在过去） | ✅ 合法 |
| val/test 能否用"本窗口内更早"的签到 | ❌ 不能 | ✅ 能（因为它严格早于 `query_time`） |

**因此 V1 与 V2 的差值不能直接归因到"因果性"这一个因素**：两者的训练期统计口径不同。
要回答"因果性修复本身带来多少变化"，必须看 §4 消融里 `v1_replica` 与 `causal_tbin` 这一对 ——
两者只差第 10 维的构造方式，其余 10 维、模型、超参、融合权重完全一致。

**这不是泄漏**：V2 在 val/test 实例上用到的、位于 val/test 窗口内的签到，都严格早于该实例的
`query_time`，是"在线部署时也拿得到"的信息。V1 只是保守地没有用它。

---

## 4. 特征组消融（只在 val 上比较）

`outputs/v2_ablation.csv`，14 行 = 7 个变体 × 2 城。
每个变体独立重训两阶段 LR（`sample=20000`、`epochs=8`、`seed=0`、`hard_k=50`，与 V1 对齐），
并在 **val** 上从 `{0, 0.5, 1.0, 2.0}` 里按 val MRR 选 RRF 融合权重（本次两城都选中 `1.0`）。

### NYC（val）

| variant | 特征集 | R@1 | R@5 | R@10 | **MRR** | wall_sec |
|---|---|---|---|---|---|---|
| `v1_replica` | V1 的 11 维（**旧窗口级 `tbin`**） | 0.1473 | 0.3362 | 0.4315 | **0.2380** | 16.2 |
| `causal_tbin` | 11 维，第 10 维换成 `tbin_causal` | 0.1472 | 0.3357 | 0.4300 | **0.2378** | 16.1 |
| `causal_tbin_hour24` | 上面 + `hour24` | 0.1475 | 0.3365 | 0.4309 | **0.2381** | 16.1 |
| `causal_tbin_weekend` | 上面 + `weekend` | 0.1472 | 0.3356 | 0.4301 | **0.2378** | 16.1 |
| `causal_tbin_roll7` | 上面 + `roll7` | 0.1473 | 0.3362 | 0.4309 | **0.2381** | 16.6 |
| `causal_tbin_roll30` | 上面 + `roll30` | 0.1473 | 0.3362 | 0.4314 | **0.2383** | 16.6 |
| `full` | 全部 6 个因果先验 | 0.1475 | 0.3371 | 0.4324 | **0.2385** | 18.1 |

### TKY（val）

| variant | R@1 | R@5 | R@10 | **MRR** | wall_sec |
|---|---|---|---|---|---|
| `v1_replica` | 0.1491 | 0.3669 | 0.4662 | **0.2514** | 22.7 |
| `causal_tbin` | 0.1491 | 0.3662 | 0.4647 | **0.2512** | 21.3 |
| `causal_tbin_hour24` | 0.1488 | 0.3666 | 0.4658 | **0.2513** | 21.6 |
| `causal_tbin_weekend` | 0.1490 | 0.3663 | 0.4647 | **0.2512** | 21.6 |
| `causal_tbin_roll7` | 0.1490 | 0.3672 | 0.4662 | **0.2515** | 21.0 |
| `causal_tbin_roll30` | 0.1490 | 0.3674 | 0.4662 | **0.2516** | 22.5 |
| `full` | 0.1488 | 0.3679 | 0.4674 | **0.2517** | 22.6 |

### 4.1 三个读数

1. **`v1_replica` 是有效的 sanity check**：NYC val **MRR 0.2380 / R@1 0.1473 / R@5 0.3362 / R@10 0.4315**，
   TKY val **MRR 0.2514 / R@1 0.1491 / R@5 0.3669 / R@10 0.4662**，
   与 V1 已发布数字（`outputs/metrics_table.csv`：**0.2380 / 0.1473 / 0.3362 / 0.4315** 与
   **0.2514 / 0.1491 / 0.3669 / 0.4662**）**逐项完全一致**。
   更强的验证：`v1_replica` 重训出的两阶段 LR 参数与 `logs/weights_v1_{CITY}.json`
   **逐位相同**（`mu`/`sd`/`w2`/`b2` 的最大绝对差均为 `0.0`），说明 V2 的流水线与 V1 完全同构。
2. **因果性修复本身几乎不改变排序能力**：NYC `causal_tbin` 0.2378 vs `v1_replica` 0.2380，
   TKY 0.2512 vs 0.2514 —— 分别是 **−0.0002 / −0.0002**。
   解释：V1 的窗口级先验对 val/test 是"用更多数据估计的同一个量"，
   而逐实例因果版在 val/test 上样本更少（只到 `query_time`），
   **信息量略降但口径更干净**，两者几乎抵消。
   **这是一个有价值（且必须诚实写出）的结论：泄漏的"修好"本身不是性能来源。**
3. **新增先验的边际贡献很小但方向一致**：`roll30`（NYC +0.0005 / TKY +0.0004 相对 `causal_tbin`）
   与 `roll7`（+0.0003 / +0.0003）是两个最有效的单项；`hour24`、`weekend` 在 ±0.0002 以内，
   `holiday` 只在 `full` 里出现、单独看没有独立变体（见 §7 局限）。
   `full` 相对 `causal_tbin`：NYC **+0.0007**、TKY **+0.0005**。

### 4.2 变体选择规则与其偏差

**规则**：取 val MRR 最高的**严格因果**变体作为正式 V2 配置（本次两城都选中 `full`）；
`v1_replica`（含旧 `tbin`）只作为诊断行，不参与最终模型选择。
**偏差声明**：变体是在 val 上选的、也在 val 上报告的，因此 §4 的表存在**轻微的选择偏差**；
且各变体 MRR 的差距（0.2378–0.2385 / 0.2512–0.2517）与配对符号检验的 p 值相比，
**处于统计噪声量级**——`full` 与 `v1_replica` 的选择不应被解读为"新特征显著更强"。
test 只对选定的 `full` 跑**一次**。

---

## 5. V1 vs V2 的同实例配对结果

正式 V2 = `full` 变体 + RRF 融合权重 1.0，与 V1 用**同一批实例、同一份候选集**
（`candidate_recall` 完全相同：NYC val 0.6727 / test 0.7030；TKY val 0.7498 / test 0.7636）。

| 城市 / split | V1 MRR | V2 MRR | ΔMRR | V2 更靠前 | 持平 | V2 更靠后 | 符号检验 p |
|---|---|---|---|---|---|---|---|
| NYC val | 0.2380 | **0.2385** | +0.0005 | 4,281 | 14,204 | 3,146 | 1.1e-39 |
| NYC test | 0.2510 | **0.2512** | +0.0002 | 4,269 | 14,777 | 3,184 | 2.8e-36 |
| TKY val | 0.2514 | **0.2517** | +0.0003 | 13,765 | 38,315 | 10,948 | 6.6e-72 |
| TKY test | 0.2533 | **0.2537** | +0.0004 | 14,125 | 37,750 | 10,945 | 6.7e-90 |

> "更靠前 / 持平 / 更靠后"只在**两个方法都命中候选集**的实例上统计（候选集相同，
> 命中与否对两个方法完全一致，故候选 miss 不影响配对）。
> p 值为这些实例上的双侧二项符号检验。

**怎么读这张表**：MRR 的绝对提升只有 **+0.0002 ~ +0.0005**（约 0.1% 相对提升），
在工程上可以忽略；但配对符号检验的 p 值极小，说明**方向非常稳定** ——
V2 在更多实例上把真值排得更靠前，且这个差不是随机抖动。
换句话说：**V2 与 V1 打平（略优），但 V2 干净**。
注意 `R@1` 上 V2 略低于 V1（NYC test 0.1548 vs 0.1550，TKY val 0.1488 vs 0.1491），
差异都在 ±0.0003 以内 —— V2 的增益集中在 R@5/R@10，即**把真值往候选集前部推**，
而不是把第一名抢过来。

### 5.1 完整 test 指标（V2，来自 `outputs/v2_metrics.csv`）

| city | split | method | n | candidate_recall | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|---|---|---|
| NYC | val | V2 | 32,156 | 0.6727 | 0.1475 | 0.3371 | 0.4324 | 0.2385 |
| NYC | test | V2 | 31,623 | 0.7030 | 0.1548 | 0.3592 | 0.4573 | 0.2512 |
| TKY | val | V2 | 84,064 | 0.7498 | 0.1488 | 0.3679 | 0.4674 | 0.2517 |
| TKY | test | V2 | 82,270 | 0.7636 | 0.1492 | 0.3709 | 0.4736 | 0.2537 |
| ALL | test | V2 | 113,893 | 0.7468 | 0.1508 | 0.3677 | 0.4691 | **0.2530** |

对照 V1 的合并 test：MRR 0.2526 / R@1 0.1510 / R@5 0.3672 / R@10 0.4675。

---

## 6. 产出文件

| 文件 | 内容 |
|---|---|
| `src/step10_causal_time.py` | 全部实现：`CityEvents` / `CausalCounters` / 特征缓存 / 两阶段 LR / RRF 融合 / 消融 / 排名文件 / 指标表 |
| `outputs/v1_ranks_v2_{CITY}_{val,test}.csv` | 4 个独立排名文件，列 `city,inst,user_id,prediction_time,query_time,true_location,cand_size,rank_V2,top10_v2`（与 R1/R2 的独立排名文件同构） |
| `outputs/v2_metrics.csv` | 与 `outputs/metrics_table.csv` 同 schema；既有 36 行**数值零漂移**（逐行核对，最大绝对差 0.0），新增 V2 的 4 行 + 合并 test 的 10 行 |
| `outputs/v2_ablation.csv` | 14 行（7 变体 × 2 城），全部 val 指标 |
| `logs/v2_config_{CITY}.json` | 配置 + 特征名 + 融合权重 + **两阶段 LR 权重** + config hash（NYC `12931835927e8afc` / TKY `21a78f66559ebb66`） |
| `logs/v2_history_{CITY}.json` | loss 曲线、耗时、训练规模、特征缓存路径、逐变体结果 |
| `logs/v2_paired_{CITY}_{split}.json` | V1 vs V2 配对统计（win/tie/loss + 符号检验 p） |
| `tests/test_time_prior.py` | 23 个单测：计数语义、特征公式（对拍暴力实现）、因果性、V1 语义回归、训练矩阵布局回归 |
| `docs/LEAKAGE_CHECK.md` | 第 7 项拆成 V1（⚠️）/ V2（✅）两条，新增第 14–19 行，§4 风险 2 改写，§5 补充提醒 |

---

## 7. 局限

1. **性能提升极小**：因果化 + 4 类新先验合计只带来 +0.0002 ~ +0.0007 的 val MRR。
   原因判断：(a) V1 的 11 维特征里 `freq`/`rec`/`pop` 已经承载了绝大部分地点-时间信息，
   时间先验是**边际冗余**的；(b) 候选集召回率天花板（0.67 / 0.75）远高于排序质量，
   瓶颈在**排序**而不是特征表达力 —— 这与 R1/R2 的结论（更强的序列模型也更弱）一致。
2. **`holiday` 没有单独变体**：因为它是 `full` 的第 6 个新特征，本轮为控制变体数量
   没有单独做 `causal_tbin_holiday`（`outputs/v2_ablation.csv` 里也没有这一行）。
   它的独立贡献**未单独测量**，不能从 `full` 的差值里分离出来。
   另外内置节假日清单是"主要假日"的子集（如不含部分地方性假日），美国 7/4 若遇周末
   不计"补休"，日本清单未含部分振替细节 —— 这会**低估**节假日效应。
3. **节假日表的口径**：美国用联邦假日、日本用国民祝日（含 `国民の休日`/`振替休日`），
   两国的"假日"文化含义并不完全等价，跨城比较 `holiday` 的绝对值意义有限。
4. **`weekend` / `holiday` 特征在"查询时刻不满足条件"时恒为 0**：这是设计使然
   （交互项），但也意味着它们的方差只在部分实例上非零。
5. **V1 与 V2 的训练期口径不同**，因此"整体差值"≠"因果性收益"；
   特征级归因只能由 §4 的受控消融给出，而消融变体之间的差距本身在噪声量级。
6. **val 上选变体 + val 上报告** → 轻微选择偏差（§4.2）。
7. **计数器的"同秒排除"是保守口径**：`ts == query_time` 的签到（**包括查询本身那一条**）
   不计入时间先验，而 V1 的用户历史状态（`cnt`/`last_ts`）是**包含**查询那一条的。
   两套口径在"用户历史"与"全局先验"之间略有错位，属于有意的保守选择。
8. **滚动窗口只到 30 天**：更长周期（季度/年度季节性）未建模。
9. **数值可复现性依赖内存布局**：见 §7.1，这是一个必须知道的实现细节。
10. **未重算共享产物**：按本轮文件边界，`outputs/metrics_*.csv`、`outputs/interface_check.json`、
    `docs/figures/*` 与 `outputs/v1_ranks_{CITY}_{split}.csv` 均**未改动**，
    共享指标表与接口校验留给整合步骤统一刷新。

### 7.1 一个必须记录的数值陷阱：`float32` 的 `mean` 依赖内存布局

第一次跑通时，`v1_replica` 的 MRR/R@1 与 V1 完全一致，但 **R@10 差 0.0006**。
根因（已定位并修复）：

* V1 的训练矩阵由 `np.concatenate(Fs)` 得到 —— **C-contiguous** 的 `float32`；
* V2 的缓存若直接用 `cache.flat[:, cols]`（fancy indexing）得到的是**另一种布局**，
  `np.ascontiguousarray` 之前的版本就是这样；
* **NumPy 对 axis 0 的 `float32` 归约是布局相关的**：同样的字节，C-contiguous 矩阵与
  跨步矩阵的 `mean` 相差最大 **0.0214**（实测，见 `tests/test_time_prior.py::test_float32_mean_is_layout_dependent`）；
* 这个 0.02 的偏移进入标准化参数 → 训练出的权重 → 少量实例跨过 R@10 的边界。

**修复**：`train_two_stage` 强制把训练矩阵转成与 V1 完全一致的 C-contiguous 布局
（`np.ascontiguousarray`），修复后 `v1_replica` 重训出的 `mu`/`sd`/`w2`/`b2`
与 `logs/weights_v1_{CITY}.json` **逐位相同（最大绝对差 0.0）**。
教训：**跨实现比较"重训出来的模型"时，除了超参，内存布局也要对齐。**

---

## 8. 复现命令

```bash
# 0) 依赖：Python 3.14 / numpy / pandas / scipy（不需要 torch）
cd <repo>

# 1) 单测（语义 + V1 回归 + 布局回归）
python -m unittest tests.test_time_prior

# 2) 全流程：建特征缓存 → 7 个消融变体 → 选变体 → 写 4 个排名文件
#    （两城可分开跑；缓存命中时每城约 3–4 分钟，含建缓存约 6–8 分钟）
python src/step10_causal_time.py ablate --city NYC
python src/step10_causal_time.py ablate --city TKY

# 3) 汇总消融表（从 logs/v2_history_*.json 重建，保留两城）
python -c "import sys; sys.path.insert(0,'src'); from step10_causal_time import write_ablation_table; write_ablation_table()"

# 4) 汇总指标表（既有方法数值零漂移 + V2 新增行）
python src/step10_causal_time.py metrics

# 5) V1 vs V2 配对统计
python -c "import sys; sys.path.insert(0,'src'); from step10_causal_time import paired_v1_v2; from poi_common import save_json; [save_json(paired_v1_v2(c,s), f'v2_paired_{c}_{s}.json') for c in ('NYC','TKY') for s in ('val','test')]"
```

**`rank_V2` 的可复算性**：`logs/v2_config_{CITY}.json` 里保存了正式 V2 的两阶段 LR 权重
（`model.w` / `model.b` / `model.mu` / `model.sd`）、特征名与融合权重，
因此**不需要重训**就能从特征缓存把 `rank_V2` 复算出来，并与
`outputs/v1_ranks_v2_{CITY}_{split}.csv` **逐实例比对**（实测：4 个文件、
231,113 个实例，`rank_V2` **全部一致**）。

特征缓存落在 `outputs/cache/v2/v2-causal-2026-12/`（已被 `.gitignore` 覆盖），
删掉即可强制重建。缓存版本号写在 `FEATURE_CACHE_VERSION`；改特征引擎时**必须**升版本号，
否则会静默复用陈旧特征。

---

## 9. 相关文档

* `docs/LEAKAGE_CHECK.md` —— 第 7 项（V1 ⚠️ / V2 ✅）、第 14–19 行、§4 风险 2、§5 提醒 6
* `docs/METHODS.md` / `docs/METHOD_CARD.md` —— 方法总览（本轮**未改**，留给整合步骤统一补 V2 卡片）
* `outputs/v2_ablation.csv`、`outputs/v2_metrics.csv` —— 本文所有数字的来源
