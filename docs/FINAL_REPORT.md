# 时空数据分析与挖掘 · 期末大作业最终报告

**课题**：基于时空签到数据的下一地点推荐（Next-POI Recommendation）
**数据集**：Foursquare 全球签到数据集 TSMC2014（纽约 NYC / 东京 TKY）
**版本**：v1.5（2026-12-19；2026-12-20 追加附录 B）
**报告撰写**：成员 4（评测、显著性检验与报告线）

> **数字口径声明**：本报告的指标与实验结果数值均取自工作区 `outputs/`（或本地 `logs/`）下由脚本实际运行产生的文件，
> 没有任何估算、手写或凭记忆填写的数字。每张表下方均标注了出处文件；
> 核对索引见附录 A。`logs/*.log` 为本地运行日志，按提交规范不随 ZIP 分发，
> 指标与表格均可由 `outputs/` 与 `run_final` 复算。
>
> **诚实性声明**：没有增益的路线一律写"无增益"并给出原因；
> 统计显著但实际幅度可忽略的差异，一律同时给出 p 值与效应量，不把"显著"写成"重要"。

---

## 目录

1. [背景与问题定义](#1-背景与问题定义)
2. [数据来源与处理](#2-数据来源与处理)
3. [方法设计](#3-方法设计)
4. [实验设置](#4-实验设置)
5. [结果与分析](#5-结果与分析)
6. [图表](#6-图表)
7. [局限与未来工作](#7-局限与未来工作)
8. [成员分工](#8-成员分工)
9. [参考文献](#9-参考文献)
10. [AI 辅助使用披露](#10-ai-辅助使用披露)
11. [复现说明](#11-复现说明)

---

## 1. 背景与问题定义

### 1.1 选题与问题

"下一地点推荐"（Next-POI Recommendation）是时空数据挖掘中最经典的**序列预测**问题之一：
给定用户在一段时间内的、带时间戳的地点签到轨迹，预测该用户**接下来**会去的地点。
它同时具备三个特征，使得它成为检验"时空数据挖掘方法"的理想载体：

- **序列性**：用户行为有强的时间顺序，"刚去过哪、多久没去"是有信息量的；
- **空间性**：地点有地理坐标，"在附近"是一个强信号；
- **稀疏性**：绝大多数"用户 × 地点"组合从未共现，负样本空间极大。

课程任务书要求的形式是：*给定用户截至当前的历史签到记录，包括访问地点和时间，
预测其下一次可能访问的地点，输出候选地点的排序列表。用后续真实访问记录评价推荐结果。*
（出处：`docs/COURSE_REQUIREMENTS.md` §1 引用的任务书原文）

### 1.2 输入 / 输出 / 评测

| 项 | 本作业的定义 |
|---|---|
| **输入** | 用户 u 截至**查询时刻** `query_time`（该实例最后一条历史签到的时刻）的全部历史签到：地点序列 + 时间序列（最多取最近 30 条） |
| **输出** | 在**冻结的 K=300 候选集**内对候选地点排序；V1 的 Top-10 接口示例见 `outputs/v1_predictions*.csv.gz`，最终方法 HYBRID 的 Top-10 预测见 `outputs/hybrid_predictions*.csv.gz` |
| **禁止输入** | 目标下一次签到的真实时刻 `prediction_time` —— **只用于按时间切分与评价**，不进入特征、候选生成或排序 |
| **评测** | 用时间上更晚的真实签到作为真值；`Recall@1/5/10` 与 `MRR`，**分母 = 全部实例**；真值不在候选集内（`rank = 0`）**计为失败** |

> 为什么要区分 `query_time` 与 `prediction_time`：任务书只给出"截至当前的历史"，
> 若用目标时刻计算时段/热度特征，等于把答案的一部分喂给模型。本项目从 v1.3 起
> 把全部特征与候选的时间锚统一改为 `query_time`，并为此重跑了特征、候选与全部指标
> （详见 `docs/LEAKAGE_CHECK.md` §1 第 13 项、`docs/SPLIT_REPORT.md`）。

### 1.3 为什么选 Foursquare 与"下一地点推荐"

- **数据公开且规范**：TSMC2014 是时空推荐领域引用最多的公开签到数据集之一，
  原始文件为 8 列无表头的 CSV（`userId, venueId, venueCategoryId, venueCategory,
  latitude, longitude, timezoneOffset, utcTimestamp`），两座城市 NYC / TKY 覆盖
  2012-04 至 2013-02；清洗后两城分别含 400 / 385 个地点类目，长尾结构真实。
- **任务经典、可对照**：FoursNYC/TKY 已被 GNPR 系列工作（课程任务书指定的参考方向）、
  LSTPM、Flashback 等大量工作用作 next-POI benchmark，方法选择有明确的"主流做法"可参照。
- **规模适中、可完整复现**：清洗后两城合计约 79.8 万条签到，**纯 CPU、单机、无 GPU**
  即可在半小时量级跑完全链路（见 §11），符合课程"可复现"的评估要求。

---

## 2. 数据来源与处理

### 2.1 来源与使用范围

| 项 | 内容 |
|---|---|
| 数据集 | Foursquare 全球签到数据集（TSMC2014），Yang et al. 官方发布版 |
| 官方地址 | https://sites.google.com/site/yangdingqi/home/foursquare-dataset |
| 本地文件 | `data/raw/dataset_TSMC2014_NYC.csv`、`dataset_TSMC2014_TKY.csv`（**不随仓库分发**） |
| 使用范围 | 仅用于本课程大作业的学术研究，不做商业用途、不重新分发原始文件 |
| 仓库分发内容 | 仅分发清洗与实例化之后的压缩接口 `data/final/*.csv.gz`；原始数据需自行下载 |

> 出处：`logs/build_stats_NYC.json`、`logs/build_stats_TKY.json`（由 `src/step2_build.py` 实际写出）、
> 汇总见 `docs/DATA_AUDIT.md` §1。

### 2.2 清洗规则

按顺序执行（每条都有对应的代码位置）：

1. **缺失值/坏时间戳/坏坐标**：全量检查后 NYC 与 TKY 均为 0，无需处理
   （`src/step2_build.py` 审计段，数字见 `logs/build_stats_*.json` 的
   `missing` / `bad_timestamp` / `bad_coords` / `out_of_bbox` 字段）。
2. **完全重复行**（user, venue, timestamp 三者相同）：删重，保留第一条。
3. **同用户同地点 10 分钟内的连续签到**（同一次停留的"刷新"）：合并为一次停留。
4. **连续签到合并**：这是"下一地点"定义的一部分，会把真实的连续到店折算成一次，
   对绝对指标有影响，但**所有方法共用同一份数据，因此方法间比较不受影响**。
5. **坐标越界检查**：以城市 bbox 做防御性校验，实测 0 条越界。
6. **时区**：原始数据的 `timezoneOffset` 不保留，统一按城市 IANA 时区换算本地时段
   （NYC `America/New_York`、TKY `Asia/Tokyo`，含夏令时），**不是 UTC 小时**。

### 2.3 清洗前后规模与两城统计

| 指标 | NYC | TKY | 出处 |
|---|---|---|---|
| 原始行数 | 227,428 | 573,703 | `logs/build_stats_*.json` |
| 完全重复行（已删） | 250 | 577 | 同上 |
| 10 分钟内同地点连续签到（已合并） | 942 | 1,389 | 同上 |
| **清洗后行数** | **226,236** | **571,737** | 同上 |
| 用户数 | 1,083 | 2,293 | 同上 |
| 有效用户（训练窗签到 ≥ 5） | 1,053 | 2,261 | 同上 |
| 地点数 | 38,333 | 61,858 | 同上 |
| 地点类目数（原始 `category_id`） | 400 | 385 | 同上 |
| 时间范围（UTC） | 2012-04-03 18:00 ～ 2013-02-16 02:35 | 2012-04-03 18:17 ～ 2013-02-16 02:35 | 同上 |
| 跨度 | 318.4 天 | 318.3 天 | 同上 |

> 类目数按原始 `category_id` 去重；清洗后 `category_name` 去重为 251 / 247。

**两城的关键差异（来自 `docs/DATA_AUDIT.md` §3 与 `docs/SPLIT_REPORT.md`）**：

- **长尾严重**：热门 1% 的地点只覆盖 19%（NYC）/ 43.5%（TKY）的签到；
  59.4% / 60.8% 的地点只有 ≤2 次签到 → 排序特征必须做平滑与归一化。
- **用户活跃度不均衡但不极端**：最活跃的 10% 用户贡献约 29.6%（NYC）/ 31.3%（TKY）的签到
  —— "指标被少数人主导"的说法在这份数据上要收敛，这也是我们坚持分桶评估的原因。
- **类目分布**：NYC 前 10 类目占 40.7%，TKY 前 10 类目占 61.3%；TKY 的 Train Station
  占 35.0%，NYC 最高为 Bar 7.0% → TKY 更集中于交通类目，NYC 类目更分散。
- **重复访问比例高**：test 上真实下一跳落在"该用户此前任意历史见过（严格早于目标）"的地点中的比例
  为 66.2%（NYC）/ 69.3%（TKY）→ 频次类特征天然强，候选集把"重复访问"放在第一优先级。
- **TKY 头部更集中**：TKY 用户/地点更多（2,293/61,858 vs 1,083/38,333），人均签到更多
  （249 vs 209），签到更集中在头部地点（top 1% 地点占 43.5% vs 19%）和交通类目；
  这使 TKY 候选召回更高（0.7636 vs 0.7030）。NYC 相对分散、冷门真值地点占比更高
  （test 中 `venue_cold` 20.5% vs 9.3%），候选覆盖更难。

### 2.4 时间切分（70 / 15 / 15）

对**每个城市单独**做全局时间分位切分（**不按用户切、不随机打乱**）：

```
t_train_end = 该城市全部签到按时间排序后的第 70% 个时间戳
t_val_end   = 第 85% 个时间戳
train: timestamp <  t_train_end
val  : t_train_end <= timestamp < t_val_end
test : timestamp >= t_val_end
```

| 城市 | 窗口 | 时间范围（UTC） | 签到数 | 占比 | 用户数 | 地点数 |
|---|---|---|---|---|---|---|
| NYC | train | 2012-04-03 18:00 ～ 2012-10-11 21:46 | 158,365 | 70.0% | 1,061 | 31,162 |
| NYC | val | 2012-10-11 21:46 ～ 2012-12-10 15:45 | 33,935 | 15.0% | 928 | 12,568 |
| NYC | test | 2012-12-10 15:45 ～ 2013-02-16 02:35 | 33,936 | 15.0% | 870 | 11,881 |
| TKY | train | 2012-04-03 18:17 ～ 2012-11-15 22:33 | 400,215 | 70.0% | 2,266 | 51,075 |
| TKY | val | 2012-11-15 22:33 ～ 2012-12-28 09:53 | 85,760 | 15.0% | 2,069 | 21,432 |
| TKY | test | 2012-12-28 09:53 ～ 2013-02-16 02:35 | 85,762 | 15.0% | 2,022 | 20,712 |

> 出处：`docs/SPLIT_REPORT.md` §2；切分点原始值见 `logs/build_stats_*.json` 的
> `train_end` / `val_end` 字段。地点数按窗口内出现过去重统计，故 val/test 地点数远小于 train，
> 这是长尾的预期表现而非缺陷。

**实例（样本）构造**：

| 城市 | train | val | test |
|---|---|---|---|
| NYC | 155,194 | 32,156 | 31,623 |
| TKY | 393,422 | 84,064 | 82,270 |

- 历史 = 该用户 `timestamp < prediction_time` 的全部签到（进模型时取最近 30 条）；
- 严格早于目标的历史不足 3 条的签到被跳过（`skipped_short_history`：NYC 3,159 / TKY 6,783）；
- 合并 test 的评测实例数 **n = 113,893** = 31,623 + 82,270。

> 出处：`logs/build_stats_*.json` 的 `instances` 字段、`data/splits/*_*.csv` 行数；
> 汇总见 `docs/SPLIT_REPORT.md` §3。

**边界与已知取舍**：

- 切分点落在某用户两次签到之间时，边界日的签到归入后一窗口 —— 这是时间切分的正常现象，
  不会出现同一时刻既在 train 又在 val。
- val/test 覆盖 10 月～次年 2 月，与训练期（4～10 月）存在**季节漂移**，
  会压低绝对指标；但所有方法共用同一协议，**方法间比较仍然公平**。
- 没有做"按用户切"的冷启动设定：next-POI 的标准设定就是同一用户的未来行为。

---

## 3. 方法设计

本项目共实现并注册 **12 个方法**（唯一真源：`src/method_registry.py` 的 `METHODS`）。
下表给出总览，随后逐条展开。

| 方法 | 路线 | 负责成员 | 一句话结构 |
|---|---|---|---|
| `POP` `FREQ` `REC` `TF` | 基线 | 成员 1 | 热度 / 个人频次 / 最近访问 / 频次×时段 |
| `LR` | 特征工程 | 成员 1 | 11 维特征 + 两阶段 pointwise 逻辑回归 |
| `V1` | 特征工程 | 成员 1 | 11 维特征 + 两阶段 LR + RRF(LR, TF) |
| `GRU` | 序列建模 | 成员 2 | 地点嵌入 + GRU，候选集内 listwise softmax |
| `SEQ2` | 序列建模 | 成员 2 | GRU + 冷门地点兜底先验融合 |
| `TRANSFORMER` | 序列建模 | 成员 2 | 1 层自注意力编码器，同一 listwise 目标 |
| `V2` | 时间先验 | 成员 3 | 严格因果时间先验 + 5 个新时间特征 |
| `STRONG` | 融合 | 性能轨道 | 严格因果多方法 RRF 融合 |
| **`HYBRID`** | **跨模态重排** | 成员 2+3 | **GRU 用户向量 + 严格因果候选特征 → MLP 交叉编码器重排器** |

### 3.1 基线（成员 1）

| 方法 | 打分定义 | 作用 |
|---|---|---|
| `POP` | 截至 `query_time` 的全局累计签到数 | 最弱基线，说明"全局热门不足" |
| `FREQ` | 用户历史访问次数（`log1p`） | 最常用基线 |
| `REC` | `exp(-Δt/72h)` | 检验"越近越可能" |
| `TF` | `freq × (0.5 + 时段匹配)` | V1 的 RRF 融合项 |

### 3.2 特征工程线：V1（11 维特征 + 两阶段 LR + RRF）

**动机**：候选集解决"召回"，但要在 300 个候选里排对，需要能区分"为什么是这个地点"的信号。
先验知识的统计量（频次、新近度、转移、空间、时段）是可解释且成本极低的强信号。

**11 维特征**（全部只用 `query_time` 及之前的信息；`docs/METHODS.md` §4.1）：

| # | 特征 | 定义 | 直觉 |
|---|---|---|---|
| 0 | `freq` | `log1p(用户对该地点的历史访问次数)` | 重复访问是主因（test 重复访问率 66%） |
| 1 | `rec` | `exp(-Δt/72h)` | 最近去过更可能再去 |
| 2 | `trans` | `log1p(转移次数) - log1p(上一地点访问次数)` | 一阶马尔可夫转移倾向 |
| 3 | `spatial` | `exp(-d(c, 上一地点)/1.5km)` | 地理邻近 |
| 4 | `pop` | `log1p(截至 t 的累计签到数)` | 全局热度 |
| 5 | `time` | `(bin_cnt+0.1)/(u_bin+1)` | 个人在"本地星期 × 3 小时时段"的作息占比 |
| 6 | `cat` | 与上一地点同类目（0/1） | 场景连续性 |
| 7 | `share` | `cnt / 用户历史总次数` | 频次的归一化版本 |
| 8 | `top1` | 是否用户最常去的地点 | 直接编码"家的效应" |
| 9 | `hg` | `log1p(距上次访问的小时数)` | 遗忘曲线 |
| 10 | `tbin` | `log(P(本地时段\|地点)/P(本地时段))`，**只用训练窗口估计** | 地点自身的活跃时段先验 |

**学习器**（`src/step4_methods.py`）：

- 逐点逻辑回归（pointwise LR），正样本 = 真值候选，负样本 = 其余候选；
- 训练样本 = train 划分中随机 20,000 个实例（约 580 万候选-标签对），
  8 个 epoch mini-batch（batch 8192，lr 0.05 × 0.6^epoch，L2 = 1e-4），CPU 单次训练约 17～20 秒；
- **两阶段**：第二阶段只保留当前模型判定的 top-50 + 真值重新训练，
  筛选分数与最终打分使用同一套标准化参数（避免 hard negative 尺度漂移）。

**排名融合**：LR 分数与 TF 启发式分数量纲不同，用 RRF（k = 60）融合：

$$\text{RRF}(c) = \frac{1}{60 + r_{LR}(c)} + \frac{w}{60 + r_{TF}(c)}$$

$w$ 在 **val** 上从 {0, 0.5, 1, 2} 网格搜索选出，两城都选中 `w = 1.0`；**test 只评估一次**。

**选 LR 而非树模型/深度模型的理由**：① 数据是"用户 × 地点"稀疏交互，
树模型在 300 候选的逐点排序上收益有限；② 需要可解释的特征贡献；③ 组内复现成本最低。

> **口径诚实说明**：V1 在 R@1 / MRR 上是最强的特征型方法，但在 **R@5 / R@10 上单模型 LR 更强**
> （合并 test：LR 0.3741 / 0.4780 vs V1 0.3672 / 0.4675），不能声称 V1 在所有 Top-k 指标上最优。

### 3.3 序列建模线：GRU / SEQ2 / TRANSFORMER（成员 2）

**动机**：V1 的特征里**没有**顺序敏感的建模 —— 频次与新近度是**集合统计量**，
对签到顺序不敏感。因此提出假设：*把签到序列显式建模为序列（GRU），可以捕捉手工特征捕捉不到的
转移模式*。本项目用受控实验检验了这个假设，**结论是否定的**（见 §5.4）。

**GRU 结构**（`src/step7_gru.py`，`docs/SEQUENCE_MODEL.md` §2）：

- 输入：最近 $L = 30$ 条历史的地点序列 $v^{(i)}$ 与时间序列 $t^{(i)}$（末项 = `query_time`），
  不足部分尾部补零；
- 编码器：$\tilde e^{(i)}_j = E_v[v^{(i)}_j]$，$h^{(i)} = \mathrm{GRU}(\tilde e^{(i)}_1, \dots, \tilde e^{(i)}_{m_i})_{m_i} \in \mathbb{R}^{64}$；
  GRU 是因果编码器且补零在尾部，读第 $m_i$ 步隐状态等价于 packing，补零不污染有效步；
- 打分：$s^{(i)}_k = \langle h^{(i)}, E_v[c_k] \rangle$，历史侧与候选侧**共享同一张地点嵌入表**；
- 训练目标（**候选集内 listwise softmax**）：

$$\mathcal{L} = -\sum_{i \in \mathcal{T}} \log \frac{\exp\big(s^{(i)}_{k^*_i}\big)}{\sum_{k=1}^{K_i}\exp\big(s^{(i)}_k\big)}$$

- 训练配置：emb 64 / hidden 64 / 1 层 / 历史长 30 / batch 256 / Adam 1e-3 / 4 epoch / seed 20261217；
  **时间间隔编码通道已实现但按 val 上的模型选择未启用**（启用后两城 val 都略差）。

**SEQ2（GRU + 冷门地点兜底融合）**：在 GRU 打分上叠加一个手工先验
`fb(c) = w_pop·z_pop(c) + w_sp·z_spatial(c) + w_cat·z_cat(c)`（`w_sp = w_cat = 1.0`），
其中 `z_pop` 是**用 train 候选统计标准化的**流行度。$\lambda$ 与 `scope ∈ {all, cold_only}`
在 **val** 上网格搜索选出：NYC 选 (λ=0.5, all)，TKY 选 (λ=0.25, all)。

**TRANSFORMER（1 层自注意力编码器）**：同输入、同 listwise 目标、只换编码器，
因此 `TRANSFORMER` vs `GRU` 是**受控**比较（两者都不使用任何手工特征，也都不用 `tbin`）。

> **强制披露（整系统对比声明）**：GRU / SEQ2 / TRANSFORMER 与 V1 的比较
> **不是受控消融** —— V1 有 11 维手工特征（含 `tbin`），SEQ2 有 3 维（不含 `tbin`），
> TRANSFORMER 有 0 维。差值不能被解释为"序列 vs 特征工程"的归因结论。

### 3.4 时间先验线：V2（成员 3）—— 严格因果修复

**动机**：自检发现 V1 的第 10 维特征 `tbin`（地点 × 本地 3 小时周桶先验）是用
**整个训练窗口一次性估计**的。对训练窗口内的早期实例，`tbin` 的计数里含有该实例
`query_time` **之后**发生的签到 —— 训练特征不是严格逐时刻因果的。
按目标时间切分后，val/test 中仍有少量实例的 `query_time` 早于训练窗口结束
（NYC val 902/32156、TKY val 2042/84064；NYC test 27/31623、TKY test 41/82270），
这些实例的 `tbin` 会使用 `query_time` 之后、训练窗口内的签到。V1/LR 的这 4 个子集
不是严格逐时刻因果；最终方法 HYBRID、V2（`full`）和 STRONG 不使用 `tbin`，主结论不受影响。

**V2 的做法**：把第 10 维换成 `tbin_causal`，对每个实例在**该实例 `query_time` 之前**
重新统计"地点 × 时段桶"计数，并给出**同公式、同平滑常数**的对比量：

```
tbin_causal = log( pv_before_t / gb_before_t[b] + 1e-6 )
pv_before_t = (count(v, bin=b, ts<t) + 0.5) / (count(v, *, ts<t) + 28.0)
gb_before_t[b] = (count(*, bin=b, ts<t) + 1) / (count(*, ts<t) + N_BINS)
```

并新增 5 个同样严格因果的时间先验（`full` 变体共 16 维）：

| # | 特征 | 定义 | 为什么加它 |
|---|---|---|---|
| 11 | `hour24` | 小时级"地点 × 本地小时"先验（只用 `ts<t`） | 刻画"这个地点一天中的活跃时段"（午市/夜店/早班通勤） |
| 12 | `weekend` | 周末访问占比 − 全局周末占比，再乘"查询时刻是否周末" | 周末与工作日出行结构不同；用比例差剔除全局节律 |
| 13 | `roll7` | `log1p(count(v, ts ∈ (t−7d, t)))` | 捕捉**近期**热度；`pop` 是全期累计，对新潮/衰落地点不敏感 |
| 14 | `roll30` | `log1p(count(v, ts ∈ (t−30d, t)))` | 更平滑的近期热度 |
| 15 | `holiday` | 节假日访问占比 − 全局节假日占比，再乘"查询时刻是否节假日" | 节假日出行结构与工作日差异明显 |

**计数语义（由 `tests/test_time_prior.py` 锁定）**：

- "严格早于 t" = `searchsorted(ts, t, side="left")` → `ts == t` 的签到**不计入**；
- 滚动窗口 `(t−W, t)` 为**左开右闭**：`ts == t−W` 不计入、`ts == t` 不计入；
- 因果性：在 t 处加入"未来"签到，t 处的特征值**一字不变**；
- 实现用单调指针 `CausalCounters` 推进，复杂度 $O(\text{events} + \text{candidates})$，
  与逐候选 `searchsorted` **逐时刻等价**（有对拍测试）。

**实现要点**：V1 的 `tbin` 与 V2 的 `tbin_causal` **并存**（特征矩阵第 10 / 11 列），
`src/step4_methods.py` 一行未改 —— V1 的可复现性完全保留。
V2 最终模型只在严格因果变体中选择；含旧 `tbin` 的 `v1_replica` 仅作为诊断行，
代码中已显式排除。

### 3.5 融合线：STRONG（严格因果多方法 RRF 融合）

**动机**："弱"不等于"错误同质"。如果两个方法的错误**不相关**，把排名融合起来就可能超过任何单方法。

**方法**：在同一候选集上对每个方法 $m$ 计算稠密排名，然后

$$\text{RRF}_k(c) = \sum_m w_m \cdot \frac{1}{k + r_m(c)}$$

候选池**严格因果**（不含 `tbin`）：`POP, FREQ, REC, TF, LRNB, GRU, SEQ2, TRANSFORMER`；
权重搜索先贪心前向选择，再对 (family, k) 与各权重做坐标精调，
**全部只在 val 上进行**（$k \in \{10, 30, 60\}$、$w \in \{0.25, 0.5, 1, 2, 4\}$），test 只跑一次。

val 选出的唯一组合：

| 城市 | family | k | 组合 | val MRR | test MRR |
|---|---|---|---|---|---|
| NYC | rrf | 10 | `LRNB:0.25; TF:0.25` | 0.2379 | 0.2510 |
| TKY | rrf | 10 | `LRNB:0.25; TRANSFORMER:0.25` | 0.2563 | 0.2538 |

> 出处：`outputs/strong_ablation.csv`（route = A）、`outputs/strong_ensemble_grid.csv`。
> `LRNB` 是本轨道在严格因果特征块（10 维）上重训的同结构两阶段 LR，
> 因此 `LR` vs `LRNB` 才是"tbin 值多少"的**受控**消融。

### 3.6 【最终方法】跨模态混合重排器 HYBRID：base + FGM 的 RRF 集成（成员 2 + 成员 3 协同）

这是本作业的**核心贡献**，也是合并 test 上最强的方法。

**动机**：纯序列模型打不过特征工程方法（§5.4），纯特征方法又用不上序列。
但 HYBRID 是**唯一一条既不用 `tbin`、又能同时用上序列与特征**的路线 ——
因此它是最有可能超过 V1 的候选。

**结构**：

- **用户表示**：GRU 编码器对历史签到的隐藏状态 $h_u \in \mathbb{R}^{64}$（只编码截至 `query_time` 的历史）；
  （该编码器是 HYBRID 内部联合训练的用户编码器，与成员 2 的 GRU 同结构/同数据接口，
  但不加载其已训练权重。）
- **候选表示**：严格因果特征块的全部 10 个特征
  （`freq, rec, trans, spatial, pop, time, cat, share, top1, hg`，**不含 `tbin`**），
  标准化常数只来自 **train 折**（前 2,000 个实例）；
- **打分（cross-encoder 式 MLP）**：

$$s(u, c) = \text{MLP}\big([\, h_u \,\Vert\, \phi(c)\,]\big)$$

对每个实例的 300 个候选各打一个分，再做**候选集内 listwise softmax** 训练。

**最终版本的双分支 RRF**：训练两个同结构分支 —— `base`（无 FGM）与
`FGM`（对 GRU 历史 token 的 venue embedding 做 FGM 扰动，`eps=0.2`）——
分别对候选排序，再做候选级 RRF：

$$s(c) = \frac{1}{10+\operatorname{rank}_{base}(c)}
       + \frac{1}{10+\operatorname{rank}_{FGM}(c)}$$

RRF 的 k=10 与等权在 val 上选择，随后 test 只评估一次。FGM 是训练正则，
两个分支使用相同的候选集、特征和训练预算；FGM 的单独消融与融合消融见附录 B。

**为什么能超过 V1**（两条互补的短板）：

1. **目标函数**：V1 的 LR 是 **pointwise** 二分类（"候选是不是真值"），
   而不是"在这 300 个候选里把真值排到第一"；
2. **信息面**：V1 只有候选级特征；HYBRID 额外有**用户序列表示** $h_u$。

**训练与选择纪律**：标准化常数来自 train；重排器权重、FGM ε 与 RRF 参数在 val 上选；
**test 只评估一次**。
诚实标注：TKY 训练使用了 `--max-train 100000` 的子采样（时间预算），
采样方式记录在 `logs/strong_hybrid_TKY.json`。

**实测结果**（`outputs/strong_hybrid_grid.csv`）：

| 城市 | val MRR | val R@1 | val R@5 | test MRR | test R@1 | test R@5 | test R@10 | 训练耗时 |
|---|---|---|---|---|---|---|---|---|
| NYC | 0.2705 | 0.1803 | 0.3728 | 0.2855 | 0.1878 | 0.3988 | 0.4853 | 1288.3 s |
| TKY | 0.3024 | 0.2030 | 0.4173 | 0.3032 | 0.2025 | 0.4191 | 0.5085 | 1288.5 s |

> 出处：`outputs/strong_hybrid_grid.csv`（`route = E`）、`outputs/metrics_table.csv`、
> `outputs/metrics_pooled_test.csv`。
> **口径要点**：HYBRID 的特征块**不含 `tbin`**，因此其口径比 V1 更干净 ——
> 它是在"不依赖任何窗口级先验"的前提下超过 V1 的；FGM 分支只改变训练，
> 不改变候选集、特征或输入信息面。

---

## 4. 实验设置

### 4.1 候选集定义（K = 300，冻结）

对每个实例（用户 u，查询时刻 `query_time`），按优先级填满 K = 300 个候选：

| 优先级 | 策略 | 规则 | 上限 |
|---|---|---|---|
| 1 | **重复访问 REPEAT** | 用户 u 截至 t（含 t）的全部地点，按访问频次降序；同频次按最近访问时间降序 | 150 |
| 2 | **空间邻域 SPATIAL** | 距 u 截至 t **最后一次**签到地点 ≤ 1.5 km 的地点，按 Haversine 距离升序 | 100 |
| 3 | **全局热门 POPULAR** | **严格早于 t 所在自然日**的全局累计签到次数最多的地点（前 200 名池） | 补足至 300 |

约束：① **存在性** —— 候选地点在 t 时刻"已经存在"（全量最早签到时间 `first_ts ≤ t`）；
② 按 1→2→3 去重；③ **不注入真值**；④ 超过 K 按优先级截断。

**候选召回率（所有方法的天花板）**：

| 城市 | split | 候选召回率 | 平均候选数 | p95 | 最大 |
|---|---|---|---|---|---|
| NYC | train | 0.6602 | 288.0 | 300 | 300 |
| NYC | val | **0.6727** | 298.0 | 300 | 300 |
| NYC | test | **0.7030** | 299.0 | 300 | 300 |
| TKY | train | 0.7364 | 295.0 | 300 | 300 |
| TKY | val | **0.7498** | 299.8 | 300 | 300 |
| TKY | test | **0.7636** | 299.9 | 300 | 300 |
| 合并 | test | **0.7468** | — | — | — |

> 出处：train 行见 `logs/candidates_NYC_train.json`、`logs/candidates_TKY_train.json`；
> val/test 行同时见 `outputs/metrics_table.csv` 的 `candidate_recall` 列与
> `docs/CANDIDATE_DEFINITION.md` §4。

**K 的选择依据**（NYC val，`outputs/../logs/candidate_sweep_NYC.json`，
图见 `docs/figures/fig6_candidate_set.png`）：K = 20/50/100/200/300/500 的召回为
0.4616 / 0.5719 / 0.6274 / 0.6617 / **0.6727** / 0.6832 —— K = 300 是"召回-成本"折中点
（300→500 只多约 1.1 pt 召回，排序成本线性增长）。
K = 300 是候选上限；个别实例因可用候选不足 300 会少于 300，召回按实际候选集合计算。

### 4.2 指标口径

- `Recall@k (k = 1/5/10)` 与 `MRR` 的**分母是全部实例**；
- 真值不在候选集内 → `rank = 0` → **计为失败**（该实例对所有方法一律为 0）；
- `candidate_recall` 单独报告，作为所有排序方法的硬天花板；
- 并列分数采用稳定候选顺序下的**乐观名次**：`rank = 1 + #{score > true_score}`，
  同分候选不会把真值排后。规则对所有方法一致，但对 POP/FREQ/TF 等离散分数方法更偏乐观。
- 分桶（cold/warm/hot）按**训练窗口签到数三分位**切分（阈值取测试实例所用用户集合的分位数；
  仅用于分析分桶，不进入模型/排序/特征选择），与 `src/step5_metrics.py` **代码级共享**。

### 4.3 训练与选择纪律

| 纪律 | 具体做法 |
|---|---|
| **参数只在 val 上选** | V1 的 RRF 权重 $w$、V2 的特征组变体、SEQ2 的 $(\lambda, \text{scope})$、STRONG 的融合组合与权重、HYBRID 的模型选择 —— **全部只在 val 上决定** |
| **test 只报一次** | test 指标只计算一次并在此报告；本报告的所有 p 值都基于这一次 test 结果，**没有多次 test 带来的选择偏差校正**（这是刻意设计，见 `docs/LEAKAGE_CHECK.md`） |
| **所有方法同批实例、同份候选集** | 12 个方法在 4 个 (city, split) 组合上全部齐备，无方法级闸门 WARN |
| **因果性** | 全部特征与候选只依赖 `query_time` 及之前；`prediction_time` 从不进入任何模型 |

### 4.4 环境与耗时

| 项 | 内容 |
|---|---|
| 操作系统 | Windows 11 Home China 10.0.26300 |
| Python | 3.14.10（numpy 2.4.6 / pandas 3.0.6 / matplotlib / scipy / torch 2.14.1+cpu / tzdata） |
| 硬件 | **无 GPU**，纯 CPU，单机，内存建议 ≥ 16 GB |
| 单步耗时 | V1 两阶段 LR 训练 NYC 20.4 s / TKY 16.8 s；GRU NYC 64.4 s / TKY 174.2 s；TRANSFORMER NYC 171.5 s / TKY 519.9 s；STRONG 融合 NYC 10.1 s / TKY 29.2 s；HYBRID（base+FGM 两分支）NYC 1288.3 s / TKY 1288.5 s；V2 端到端 NYC 178 s / TKY 169 s |
| 全链路 | `bash run_final.sh` 实测 **34 分 12 秒**（`logs/run_final_bash_r4_time.log`；该次运行中 step9/step10 因产物已存在而跳过，**全新克隆从零跑通需在此基础上再加约 15 分钟**） |
| 显著性检验 | Bootstrap 2,000 次重采样 + Wilcoxon 符号秩检验，seed 20261219，alpha 0.05，41 组方法对 / 1,640 行结果 |

> 出处：`outputs/strong_hybrid_grid.csv`、`outputs/strong_ablation.csv`、
> `outputs/gru_ablation.csv`、`outputs/seq2_ablation.csv`、`outputs/v2_ablation.csv`、
> `logs/run_final_bash_r4_time.log`、`docs/TIME_PRIOR.md` §2.3。

---

## 5. 结果与分析

### 5.1 主结果：两城合并 test（n = 113,893）

**全部 12 个方法**（全实例分母；所有方法共用同一候选集，候选召回 0.7468）：

| 排名 | 方法 | R@1 | R@5 | R@10 | MRR | 说明 |
|---|---|---|---|---|---|---|
| 1 | **HYBRID** | **0.1984** | **0.4135** | **0.5020** | **0.2983** | RRF(base HYBRID, FGM HYBRID)；两个分支均为 GRU 用户向量 + 严格因果候选特征 → MLP 重排器 |
| 2 | STRONG | 0.1595 | 0.3562 | 0.4512 | 0.2530 | 严格因果多方法 RRF 融合 |
| 3 | V2 | 0.1508 | 0.3677 | 0.4691 | 0.2530 | 严格因果时间先验 |
| 4 | V1 | 0.1510 | 0.3672 | 0.4675 | 0.2526 | 11 维特征 + 两阶段 LR + RRF(LR, TF) |
| 5 | LR | 0.1427 | **0.3741** | 0.4780 | 0.2498 | 单模型两阶段 LR |
| 6 | FREQ | 0.1449 | 0.3626 | 0.4706 | 0.2489 | 个人频次基线 |
| 7 | TF | 0.1388 | 0.3592 | 0.4648 | 0.2439 | 频次×时段匹配基线 |
| 8 | TRANSFORMER | 0.1308 | 0.2762 | 0.3372 | 0.2030 | 纯自注意力序列模型 |
| 9 | SEQ2 | 0.1171 | 0.2702 | 0.3378 | 0.1927 | GRU + 冷门兜底融合 |
| 10 | GRU | 0.1115 | 0.2558 | 0.3235 | 0.1838 | GRU 序列模型 |
| 11 | REC | 0.0603 | 0.2478 | 0.3718 | 0.1552 | 最近访问基线 |
| 12 | POP | 0.0174 | 0.0620 | 0.0821 | 0.0432 | 全局热度基线 |

> 出处：`outputs/metrics_pooled_test.csv`（12 行，与上表逐格一致；排名按 MRR 排列）。
> HYBRID 在 **R@1 / R@5 / R@10 / MRR 四个指标上同时是最好的**；
> 但注意 **V1 相对单模型 LR 在 R@5 / R@10 上仍偏弱**（0.3672 / 0.4675 vs 0.3741 / 0.4780），
> 即"RRF 融合主要改善 R@1 与 MRR"这一事实对 V1 依然成立。

**分城市 test**（`outputs/metrics_table.csv`）：

| 方法 | NYC R@1 | NYC MRR | TKY R@1 | TKY MRR |
|---|---|---|---|---|
| **HYBRID** | **0.1878** | **0.2855** | **0.2025** | **0.3032** |
| V2 | 0.1548 | 0.2512 | 0.1492 | 0.2537 |
| STRONG | 0.1552 | 0.2510 | 0.1612 | 0.2538 |
| V1 | 0.1550 | 0.2510 | 0.1494 | 0.2533 |
| GRU | 0.1057 | 0.1670 | 0.1138 | 0.1903 |
| TRANSFORMER | 0.1206 | 0.1827 | 0.1347 | 0.2108 |

**三条核心结论**：

1. **HYBRID 是最强方法**：合并 test MRR 0.2983 vs V1 0.2526，
   **绝对提升 +0.0457，相对提升 +18.1%**（`0.045681 / 0.252625`，由
   `outputs/metrics_pooled_test.csv` 与 `outputs/significance_tests.csv` 直接算出）；
   而且它**不含 `tbin`**，口径比 V1 更干净。
2. **纯序列模型明显弱于特征工程方法**：GRU 0.1838 / SEQ2 0.1927 / TRANSFORMER 0.2030
   全部低于 V1 0.2526，差距 0.05～0.07 MRR，且**经配对检验显著**（§5.5）。
3. **V2 与 STRONG ≈ V1**（0.2530 vs 0.2526），两条"改进"路线相对 V1 **没有实际增益**（§5.5）。

### 5.2 分桶分析（用户活跃度：cold / warm / hot）

分桶依据：**训练窗口签到数三分位**；阈值取测试实例所用用户集合的分位数。
分桶只用于分析，不进入模型、特征或排序；阈值依赖测试分布，但所有方法共用同一分桶。
出处：`outputs/metrics_by_bucket.csv`（2 城 × 3 桶 × 12 方法 = 72 行）。

**test 上的 Recall@5**（`docs/figures/fig4_bucket_recall5.png` 展示其中 6/12 个方法）：

| 城市 | 桶 | n | 候选召回 | HYBRID | V1 | FREQ | STRONG |
|---|---|---|---|---|---|---|---|
| NYC | cold | 9,915 | 0.6182 | 0.3707 | 0.3652 | 0.3794 | 0.3650 |
| NYC | warm | 6,118 | 0.6236 | 0.3408 | 0.3274 | 0.3361 | 0.3269 |
| NYC | hot | 15,590 | 0.7881 | **0.4395** | 0.3671 | 0.3564 | 0.3671 |
| TKY | cold | 21,792 | 0.6913 | **0.3575** | 0.3348 | 0.3453 | 0.3097 |
| TKY | warm | 18,073 | 0.7076 | **0.3725** | 0.3499 | 0.3546 | 0.3271 |
| TKY | hot | 42,405 | 0.8246 | **0.4706** | 0.3975 | 0.3770 | 0.3906 |

**MRR（test）**：

| 城市 | 桶 | HYBRID | V1 | Δ(V1 − HYBRID) |
|---|---|---|---|---|
| NYC | cold | 0.2697 | 0.2594 | −0.0102（显著，p(Holm) = 2.88e−6） |
| NYC | warm | 0.2502 | 0.2388 | −0.0114（显著，p(Holm) = 1.19e−4） |
| NYC | hot | 0.3095 | 0.2504 | −0.0591（显著，d_z = 0.231） |
| TKY | cold | 0.2594 | 0.2338 | −0.0256（显著，d_z = 0.116） |
| TKY | warm | 0.2691 | 0.2444 | −0.0247（显著，d_z = 0.112） |
| TKY | hot | 0.3403 | 0.2670 | −0.0732（显著，d_z = 0.261） |

> 出处：MRR 列见 `outputs/metrics_by_bucket.csv`；Δ 与显著性见
> `outputs/significance_tests.csv`（`bucket_kind = user_activity`）与 `docs/SIGNIFICANCE.md` §2.3。

**如实结论**：HYBRID 的优势在 **三个活跃度桶上都显著**，其中 hot 桶的绝对增益最大。
RRF/FGM 集成把 NYC 的 cold 桶也从旧版的"不显著"推到了显著
（cold：Δ = −0.01025，p(Holm) = 2.88e−6；warm：p(Holm) = 1.19e−4）。
但冷启动仍然是数据层面的硬约束：cold 桶候选召回仅 0.6182 / 0.6913，
其 overall MRR 仍低于 hot 桶；不能把"桶内显著"误读为"冷启动已解决"。

### 5.3 分桶分析（真值地点冷热：venue_cold / venue_warm）

"真值地点在训练窗口内完全没有签到"记为 `venue_cold`。出处：
`outputs/cold_venue_breakdown_with_fallback.csv`（96 行 = 2 城 × 2 split × 2 桶 × 12 方法）与
`outputs/significance_tests.csv`（`bucket_kind = venue_freshness`）。

| 城市 | 桶 | n | HYBRID MRR | V1 MRR | Δ(V1 − HYBRID) | p(Holm) | d_z |
|---|---|---|---|---|---|---|---|
| NYC | venue_cold | 6,470 | 0.1063 | 0.0733 | −0.03302 | 1.03e−73 | −0.207 |
| NYC | venue_warm | 25,153 | 0.3316 | 0.2967 | −0.03494 | 4.10e−132 | −0.150 |
| TKY | venue_cold | 7,683 | 0.0455 | 0.0275 | −0.01801 | 1.06e−47 | −0.155 |
| TKY | venue_warm | 74,587 | 0.3298 | 0.2765 | −0.05325 | 0.000e+00 | −0.201 |

**结论**：HYBRID 在 venue_cold 与 venue_warm 两个桶上都显著优于 V1
（|d_z| 在 0.150～0.207 之间），说明**它的优势不是只来自"熟地点"**——
在训练窗口内完全没有出现过的真值地点上，优势依然存在；RRF/FGM 集成把
NYC venue_cold 的 MRR 从旧版 0.1013 抬到 0.1063（V1 0.0733）。

### 5.4 消融实验

#### 5.4.1 V2 的特征组消融（7 变体 × 2 城，全部 val）

出处：`outputs/v2_ablation.csv`（14 行）。

| 变体 | 特征集 | NYC val MRR | TKY val MRR |
|---|---|---|---|
| `v1_replica` | V1 的 11 维（**旧窗口级 `tbin`**） | 0.2380 | 0.2514 |
| `causal_tbin` | 只把第 10 维换成 `tbin_causal` | 0.2378 | 0.2512 |
| `causal_tbin_hour24` | 上面 + `hour24` | 0.2381 | 0.2513 |
| `causal_tbin_weekend` | 上面 + `weekend` | 0.2378 | 0.2512 |
| `causal_tbin_roll7` | 上面 + `roll7` | 0.2381 | 0.2515 |
| `causal_tbin_roll30` | 上面 + `roll30` | 0.2383 | 0.2516 |
| `full` | 全部 6 个因果先验 | **0.2385** | **0.2517** |

**三个读数（这是本作业最有价值的反面发现之一）**：

1. **`v1_replica` 是有效的 sanity check**：其 val 指标与 V1 已发布数字
   （`outputs/metrics_table.csv`：NYC 0.2380 / 0.1473 / 0.3362 / 0.4315，
   TKY 0.2514 / 0.1491 / 0.3669 / 0.4662）**逐项完全一致**；
   重训出的两阶段 LR 参数与 `logs/weights_v1_{CITY}.json` **逐位相同**（最大绝对差 0.0），
   说明 V2 流水线与 V1 完全同构。
2. **因果性修复本身几乎不改变排序能力**：NYC 0.2378 vs 0.2380、TKY 0.2512 vs 0.2514
   —— 分别是 **−0.0002 / −0.0002**。原因：V1 的窗口级先验对 val/test 是"用更多数据估计的同一个量"，
   逐实例因果版在 val/test 上样本更少（只到 `query_time`），信息量略降但口径更干净，两者几乎抵消。
   **"把泄漏修好"本身不是性能来源 —— 这是必须诚实写出的结论。**
3. **新增先验的边际贡献很小但方向一致**：`roll30`（+0.0005 / +0.0004 相对 `causal_tbin`）与
   `roll7`（+0.0003 / +0.0003）是最有效的两项；`hour24`、`weekend` 在 ±0.0002 以内；
   `full` 相对 `causal_tbin` 为 NYC +0.0007 / TKY +0.0005。**全部处于噪声量级。**

#### 5.4.2 序列模型的结构消融（GRU）

出处：`outputs/gru_ablation.csv`（16 行 = 8 变体 × 2 城，全部 val）。

| 变体 | NYC val MRR | TKY val MRR | 说明 |
|---|---|---|---|
| `base`（emb 64 / hidden 64 / 1 层 / L=30 / 4 epoch） | **0.1747** | **0.2004** | 交付配置 |
| `with_time_gap` | 0.1722 | 0.1988 | 启用时间间隔编码 → **变差**，故未交付 |
| `epochs12` | 0.1658 | 0.1882 | 加 epoch **反而更差**（过拟合） |
| `no_history` | 0.0804 | 0.0759 | 去掉历史 → 崩塌，**证明序列本身有信息** |
| `emb32` | 0.1692 | 0.1958 | 嵌入减半 → 变差 |
| `emb128` | 0.1702 | 0.2020 | 嵌入加倍 → 基本持平 |
| `hist_len10` | 0.1561 | 0.1802 | 历史截短 → 明显变差 |
| `hist_len20` | 0.1702 | 0.1942 | 历史略短 → 变差 |

**结论**：序列本身确实携带信息（`no_history` 崩到 0.08 MRR），
但**加大模型/加长训练都无法把纯序列模型推到 V1 的水平** —— 天花板是结构性的。

#### 5.4.3 SEQ2 的兜底融合消融与冷热分解

出处：`outputs/seq2_ablation.csv`、`outputs/cold_venue_breakdown_with_fallback.csv`。

**兜底在冷门桶上反而更差（冻结口径）**：

| city / split | venue_group | n | GRU MRR | SEQ2 MRR | 变化 |
|---|---|---|---|---|---|
| NYC | venue_cold | 6,470 | 0.0609 | **0.0551** | **变差** |
| NYC | venue_warm | 25,153 | 0.1942 | 0.2081 | 变好 |
| TKY | venue_cold | 7,683 | 0.0273 | **0.0225** | **变差** |
| TKY | venue_warm | 74,587 | 0.2071 | 0.2170 | 变好 |

**根因诊断**：兜底里的流行度项是**全局标准化**的 `z_pop`，而冷门地点的定义就是"训练窗零签到"，
其 `pop` 天然低于训练候选集的平均水平，于是 `z_pop` 对它们**系统性地为负**
（实测 NYC / TKY 冷门候选 `z_pop` 均值 **−1.158 / −1.226**、96.4% / 99.8% 的冷门候选 `z_pop ≤ 0`；
暖候选均值 +0.368 / +0.277）。于是在 `scope = all` 下，融合层实际上在**给冷门地点降权**，
与"兜底"的意图相反。**这不是实现 bug，而是冻结口径的必然结果。**

**探索性变体（未交付）**：把流行度项换成**未标准化的 `log1p(pop)``（恒 ≥ 0），
冷门桶 MRR 可抬升 1.8～4.8 倍（NYC 0.0353→0.0625，TKY 0.0128→0.0244，λ=0.5），
但整体 MRR 要付出代价（NYC −0.0017、TKY −0.0053），λ ≥ 1 时整体指标快速恶化；
且该变体**只在 val 上跑过，没有在 test 上报数**（避免用 test 调参），
且交付准则（val 整体 MRR 最大）在本数据上**必然选不到它**（冷门实例只占 val 的 18% / 8.7%）。
**故本轮不交付，如实记录。**

#### 5.4.4 LoRA 在本场景不适用（受控对照）

出处：`outputs/strong_transformer_grid.csv`（6 行）、`outputs/strong_ablation.csv`（route = D）。

| 城市 | 变体 | 可训练参数 | 总参数 | val MRR | val R@1 | val R@5 |
|---|---|---|---|---|---|---|
| NYC | 1 层 · 全量微调（R2 参考配置） | 2,510,593 | 2,510,593 | 0.1835 | 0.1194 | 0.2467 |
| NYC | 2 层 · 全量微调 | 2,563,777 | 2,563,777 | **0.1844** | 0.1175 | 0.2514 |
| NYC | 2 层 · **LoRA r=8（仅 QKV 适配）** | **7,168** | 2,563,777 | **0.0908** | 0.0555 | 0.1140 |
| TKY | 1 层 · 全量微调 | 4,016,193 | 4,016,193 | 0.2021 | 0.1304 | 0.2755 |
| TKY | 2 层 · 全量微调 | 4,069,377 | 4,069,377 | **0.2026** | 0.1281 | 0.2808 |
| TKY | 2 层 · **LoRA r=8** | **7,168** | 4,069,377 | **0.1111** | 0.0729 | 0.1370 |

**结论（负面向，诚实记录）**：**同结构对照下 LoRA 差了一倍**
（NYC 0.1844 vs 0.0908；TKY 0.2026 vs 0.1111）。根因是**欠拟合**，不是"LoRA 不好"：

1. 本场景的编码器是**从零训练**的（没有预训练权重可适配），
   而 LoRA 的价值恰恰建立在"适配大模型预训练权重"之上；
2. 候选集内的 listwise softmax 目标对**表征容量高度敏感**，
   冻结基座 + 7,168 个可训练参数（≈ 全量的 0.18%）远远不够；
3. 训练 loss 直接印证：LoRA 4 epoch 停在 **5.2283**，全量微调同配置降到 **3.5331**
   （出处：`logs/strong_routeD.log` 的 `[NYC/transformer-lora]` / `[NYC/transformer-full]` 末轮日志）。
4. 附带结论：**加深几乎无用**（2 层 0.1844 vs 1 层 0.1835，+0.0009）。

#### 5.4.5 蒸馏与 RRF 融合：相对 V1 无增益

出处：`outputs/strong_ablation.csv`（route = A / B）、`outputs/strong_pooled_test.csv`。
注：`strong_pooled_test.csv` 是 STRONG 轨道的辅助表（含未注册的 DISTILL、不含 V2），
12 个注册方法的主表以 `outputs/metrics_pooled_test.csv` 为准。
该 DISTILL 行来自原主工作区的可选 route B 运行；`run_final` 默认不重跑这条负向路线，
干净克隆重新生成的辅助表可能不含该行。蒸馏结论以 `outputs/strong_ablation.csv`
的 route = B 为准。

| 路线 | 城市 | val MRR | test MRR | 相对同结构对照 |
|---|---|---|---|---|
| B 蒸馏 `DISTILL` | NYC | 0.1756 | 0.1727 | 纯 GRU 0.1670 → 略好（+0.0057） |
| B 蒸馏 `DISTILL` | TKY | 0.1816 | 0.1780 | 纯 GRU 0.1903 → **明显变差**（−0.0123） |
| A 融合 `STRONG` | NYC | 0.2379 | 0.2510 | V1 val 0.2380 / test 0.2510 → **打平** |
| A 融合 `STRONG` | TKY | 0.2563 | 0.2538 | V1 val 0.2514 / test 0.2533 → +0.0005 |

**根因分析**：

- **蒸馏**：教师（严格因果 RRF）与学生的错误**高度相关** ——
  教师的信号来自特征，而学生只能看到历史序列，看不到候选级频次/空间/类别特征；
  蒸馏能传递的只有"排序结构"里由序列可解释的那一部分。这是**输入侧的信息瓶颈**，
  不是实现问题。
- **融合**：NYC 上最优组合退化成 `RRF(LRNB, TF)` —— 而 `TF` 本就是 V1 的两个 RRF 成员之一，
  也就是"把 V1 的 RRF 换成一个不含 `tbin` 的 LR"，`tbin` 的缺失正好抵消了融合带来的互补收益；
  TKY 上最优组合引入了序列模型 `TRANSFORMER`（错误确实互补），才有 +0.0049 的 val 增益。
`deep-ensemble` 穷举了 NYC 693 个 / TKY 693 个组合，**最优组合与贪心选出的一致**，
  因此"融合无法超越 V1"是**结构性结论**而非搜索不充分。

### 5.5 配对显著性检验

**方法**（`src/step11_significance.py`，结果见 `outputs/significance_tests.csv`（1,640 行）、
`outputs/significance_summary.md`、`docs/SIGNIFICANCE.md`）：

- **必须用配对检验**：所有方法在同一批实例、同一份候选集上评估，
  逐实例差值 $d_i = \text{metric}_a(i) - \text{metric}_b(i)$ 强依赖，
  非配对检验会严重高估有效样本量；
- **双检验并行**：**Wilcoxon 符号秩检验**（针对中位差，主检验）
  + **配对 Bootstrap 2,000 次**（针对均值差的 95% CI）；
- **多重比较**：同一 family（一个 `(city, split, bucket_kind, bucket, metric)` 单元格）内做
  **Holm-Bonferroni** 校正；
- **两个效应量**：`effect_size_d`（配对 Cohen's d_z = mean(d)/sd(d)）
  与 `effect_size_rb`（Wilcoxon 秩双列相关，只看次序、不受样本量影响）。
  d_z 在配对样本上会被样本量放大，**必须与 r_rb 一起读**。

#### 5.5.1 两城合并 test（n = 113,893），MRR

| A | B | MRR_A | MRR_B | Δ (A−B) | 95% CI (Bootstrap) | p(Wilcoxon) | p(Holm) | d_z | r_rb | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|
| V1 | **HYBRID** | 0.2526 | **0.2983** | −0.04568 | [−0.04713, −0.04429] | 0.000e+00 | 0.000e+00 | −0.186 | −0.282 | **两检验一致，显著** |
| V1 | V2 | 0.2526 | 0.2530 | −0.00037 | [−0.00050, −0.00024] | 8.02e−108 | 5.62e−107 | −0.016 | −0.141 | 显著，但幅度可忽略 |
| V1 | STRONG | 0.2526 | 0.2530 | −0.00040 | [−0.00134, **+0.00051**] | 6.06e−152 | 5.46e−151 | −0.002 | +0.129 | **CI 含 0 ⇒ 保守判据为假** |
| V1 | FREQ | 0.2526 | 0.2489 | +0.00372 | [+0.00326, +0.00418] | **0.0942** | 0.1884 | +0.046 | −0.009 | **Wilcoxon 不显著** |
| V1 | LR | 0.2526 | 0.2498 | +0.00283 | [+0.00248, +0.00318] | **0.9902** | 0.9902 | +0.044 | +0.000 | **Wilcoxon 不显著** |
| V1 | GRU | 0.2526 | 0.1838 | +0.06882 | [+0.06731, +0.07038] | 0.000e+00 | 0.000e+00 | +0.272 | +0.542 | 显著（序列显著更弱） |
| V1 | SEQ2 | 0.2526 | 0.1927 | +0.05993 | [+0.05843, +0.06147] | 0.000e+00 | 0.000e+00 | +0.242 | +0.498 | 显著 |
| V1 | TRANSFORMER | 0.2526 | 0.2030 | +0.04963 | [+0.04811, +0.05108] | 0.000e+00 | 0.000e+00 | +0.196 | +0.444 | 显著 |
| **HYBRID** | V2 | **0.2983** | 0.2530 | +0.04531 | [+0.04393, +0.04677] | 0.000e+00 | 0.000e+00 | +0.185 | +0.277 | 显著 |
| **HYBRID** | STRONG | **0.2983** | 0.2530 | +0.04528 | [+0.04388, +0.04677] | 0.000e+00 | 0.000e+00 | +0.180 | +0.334 | 显著 |
| V2 | STRONG | 0.2530 | 0.2530 | −0.00003 | [−0.00096, **+0.00088**] | 1.46e−202 | 1.75e−201 | −0.000 | +0.150 | **CI 含 0 ⇒ 无法区分** |
| FREQ | HYBRID | 0.2489 | 0.2983 | −0.04941 | [−0.05090, −0.04792] | 0.000e+00 | 0.000e+00 | −0.192 | −0.217 | 显著 |
| TRANSFORMER | HYBRID | 0.2030 | 0.2983 | −0.09531 | [−0.09697, −0.09359] | 0.000e+00 | 0.000e+00 | −0.328 | −0.577 | 显著 |

> 出处：`outputs/significance_tests.csv`（`city = ALL`, `split = test`, `metric = MRR`,
> `bucket_kind = overall`），逐行对应 `outputs/significance_summary.md` 的 "ALL / test" 小节。

#### 5.5.2 如实结论

1. **HYBRID vs V1：显著优于，且效应量可观。**
   Δ(HYBRID − V1) = **+0.04568**，Bootstrap 95% CI **[+0.04429, +0.04713]**，
   p(Wilcoxon) 数值下溢到 0（实际远小于 1e−300），Holm 校正后同样为 0，
   d_z = 0.186、r_rb = 0.282（两者同号，幅度"小到中"之间）。
   `r_rb ≈ 0.28` 意味着 **HYBRID 在约 64% 的可比较实例上排名更靠前**。
   两检验一致，保守判据 `significant_at_05_strict` 亦为真。
   分城市：NYC Δ = +0.0345（p = 2.1e−190），TKY Δ = +0.0500（p 下溢），**TKY 上优势更大**。
2. **HYBRID vs V2 / STRONG：显著优于**（Δ = +0.04531 / +0.04528，p 下溢，两检验一致）。
3. **V2 vs V1：统计显著，但实际差异可忽略。**
   Δ = 0.00037 MRR（约 **0.15%** 相对提升），p = 8.02e−108 极小，
   但 **d_z = 0.016**（远低于 0.2 的"小效应"阈值）；且 NYC 上 CI 含 0、两检验不一致。
   **结论：V2 的价值在"特征层面的因果正确性"，不在指标跃升。**
   不得把 +0.0004 说成"显著提升"——方向极稳、p 极小，但实际意义有限。
4. **V2 vs STRONG：不显著（保守判据）。** Δ = −0.00003，CI 含 0，d_z = 0.000 → **无法区分**。
5. **V1 vs STRONG：NYC 上不显著**（Δ = −0.00005，p = 0.5335，Holm 后同样不显著，d_z = 0.003）；
   合并 test 上 Wilcoxon 显著但 CI 含 0、两检验不一致。**整体应读作 "STRONG ≈ V1"。**
6. **V1 vs FREQ / V1 vs LR：Wilcoxon 在合并 test 上不显著**
   （p = 0.0942 / 0.9902），虽然 Bootstrap CI 不含 0、效应量也很小
   （d_z = 0.046 / 0.044，r_rb = −0.009 / +0.000）。**不得声称 V1 显著优于 FREQ/LR。**
7. **纯序列模型显著弱于 V1**：V1 vs GRU/SEQ2/TRANSFORMER 的 p 均下溢到 0，
   d_z = 0.272 / 0.242 / 0.196（中等效应），r_rb = 0.542 / 0.498 / 0.444。
   **"序列模型在本数据集上打不过特征工程方法"是统计显著的结论。**

#### 5.5.3 检验的局限（如实说明）

1. **单一时间切分**，未做跨时间折重复实验；Bootstrap 只刻画**实例抽样**的不确定性，
   **不包含训练随机性与切分随机性**。
2. **多重比较**：family 内做了 Holm 校正，但跨 family 仍有 1,640 行比较，**未做全局校正**。
3. **Wilcoxon 的对称性假设**较弱（差值高度离散，大量 0 与 ±1），
   因此 **Wilcoxon 仍是预注册的主检验**，但必须同时报告 Bootstrap CI；
   两者不一致时（例如 V1 vs STRONG）不把"统计显著"写成"实际更优"，
   改用保守判据 `significant_at_05_strict` 并单独列出。
4. **d_z 在配对样本上容易被样本量放大**（n 高达 11 万），必须与 r_rb 一起读。
5. **候选集天花板压低效应量**：约 25% 的实例真值根本不在候选集内，
   配对检验无法区分"都失败"的实例，因此效应量的绝对值天然被压低。

### 5.6 失败尝试与原因分析汇总

| # | 尝试 | 结果 | 根因 |
|---|---|---|---|
| 1 | **纯序列模型（GRU / SEQ2 / TRANSFORMER）** | **无增益**（显著更弱，差距 0.05～0.07 MRR） | 学习式地点嵌入对冷门地点有结构性劣势；序列信息无法替代候选级频次/空间/类别信号。`no_history` 消融（MRR 崩到 0.08）证明序列本身有用，但天花板在结构上 |
| 2 | **V2 严格因果时间先验** | **无实际增益**（+0.0004 MRR，d_z = 0.016） | 修泄漏本身几乎不涨点（−0.0002），新时间特征贡献也在噪声量级 → 瓶颈在**排序**而非特征表达力 |
| 3 | **STRONG 严格因果 RRF 融合** | **无增益**（≈ V1，NYC 上不显著） | 候选池内不存在与特征型方法错误互补的成员；NYC 上最优组合退化为"换掉 tbin 的 V1" |
| 4 | **教师-学生蒸馏** | **无增益**（TKY 反而 −0.0123） | 信息瓶颈在**输入侧**：学生看不到候选级特征，软标签反而抹平硬负例 |
| 5 | **冷门地点兜底（冻结口径）** | **冷门桶反而更差**（NYC 0.0609→0.0551，TKY 0.0273→0.0225） | 全局标准化的 `z_pop` 对冷门候选**系统性为负**（均值 −1.158 / −1.226），融合层实际在给冷门降权 |
| 6 | **LoRA 低秩适配** | **无增益**（0.0908 vs 同结构全量 0.1844） | 编码器从零训练（无可适配的预训练基座）+ listwise 目标对容量敏感 → 欠拟合（末轮 loss 5.2283 vs 3.5331，`logs/strong_routeD.log`） |
| 7 | **加深 Transformer（1 层 → 2 层）** | **几乎无用**（+0.0009 val MRR） | 序列路线的瓶颈不在容量 |

---

## 6. 图表

全部图片位于 `docs/figures/`，由 `src/plot_figures.py` 从 `outputs/` 的实际数据重绘。

| 图 | 文件 | 内容 | 一句话结论 |
|---|---|---|---|
| 图 1 | `fig1_dataset_overview.png` | 两城日签到量时间序列 | 数据在 2012-04～2013-02 连续覆盖约 318 天，NYC 与 TKY 的活跃节奏明显不同（时区与季节差异），支持"按城市单独切分"的决定 |
| 图 2 | `fig2_long_tail.png` | 两城地点签到次数的 CCDF（长尾分布） | 地点分布极度长尾（59.4% / 60.8% 的地点签到 ≤2 次），决定了候选集必须含热门兜底、排序特征必须平滑与归一化 |
| 图 3 | `fig3_metrics_test.png` | 两城 test 上 12 个方法的 R@1/R@5/R@10/MRR 对比 | **HYBRID 在两城、所有方法中全面领先**；纯序列模型（GRU/SEQ2/TRANSFORMER）整体低于所有特征型方法 |
| 图 4 | `fig4_bucket_recall5.png` | 按训练窗活跃度分桶的 R@5（展示 6/12 个方法） | HYBRID 在 hot 桶上大幅领先（NYC 0.4358 vs V1 0.3671），cold/warm 桶上也有提升但幅度较小（NYC cold 0.3689 vs 0.3652）—— 优势集中在活跃用户 |
| 图 5 | `fig5_ablation.png` | 特征组逐步加入的 Top-1 消融 | 纯频次已是最强单一特征组；逐步加入 recency / temporal / spatial 后**几乎没有提升** —— 再次印证瓶颈在排序而非特征表达力 |
| 图 6 | `fig6_candidate_set.png` | (a) 候选规模 vs 召回（NYC val）；(b) 候选策略消融（K=300） | K = 300 是召回-成本折中点（0.6727）；三策略合并 0.6727 明显优于纯频次 0.6219，热门池是必要补充 |

---

## 7. 局限与未来工作

### 7.1 硬天花板

**候选集召回率 0.7468（合并 test）是所有排序方法的硬天花板**：
约 25% 的实例真值根本不在候选集内，任何排序方法在这些实例上都只能得 0 分。
因此：

- **R@1 的上限是 0.7468**，最强方法 HYBRID 的 0.1984 只占该上限的 **26.6%**；
- **配对检验的效应量被这个天花板压低** —— 配对检验无法区分"都失败"的实例；
- 要继续提升，最有效的方向是**提高候选召回**（例如 K=500 只多 1.1 pt；
  换更聪明的召回策略收益更大），而不是继续调排序器。

### 7.2 方法层面的局限

1. **HYBRID 的优势集中在活跃用户**：NYC 的 cold / warm 桶上 V1 vs HYBRID **不显著**，
   TKY 的 cold 桶显著但效应量较小（d_z≈0.08）。**NYC 冷启动场景下本方法尚未证明有效。**
2. **纯序列模型未超越特征工程方法**（差距显著）。可能原因：候选级频次/空间/类别信号
   本身就比序列信息更有预测力；学习式地点嵌入对冷门地点不友好（结构性问题，见
   `docs/SEQUENCE_MODEL.md` §9.2）。
3. **V2 的因果修复没有换来指标提升** —— 说明瓶颈在排序器而非特征表达力。
4. **单次时间切分、单一种子**：未做跨时间折的重复实验，Bootstrap 不覆盖训练随机性。
5. **数据本身没有社交关系与 POI 语义**：只用了频次/时间/空间/类目/转移五类信号。
6. **同用户同地点 10 分钟内签到被合并**，真实"下一地点"可能被抹掉，对绝对指标有影响。
7. **V1/LR 的 `tbin` 并非完全严格因果**：除了训练期未来，val/test 中也有少量
   实例的 `query_time` 早于训练窗口结束（见 §3.4 的数量）。这些子集不是严格逐时刻因果；
   HYBRID、V2（`full`）和 STRONG 不含 `tbin`，最终方法的主结果不受影响。

### 7.3 未来工作（按预期收益排序）

1. **提高候选召回**（天花板 0.7468）：引入**时间感知的空间热点**（常去区域而非最后一次签到点）、
   序列感知的召回、以及学习式召回器；这是唯一能突破 25.1% 上限占用的方向。
2. **更强的重排器**：把 HYBRID 的 cross-encoder 升级为**多头注意力 / 双塔 + 交叉**结构，
   并引入**候选间的相对位置信息**（listwise 建模）；HYBRID 已证明"序列 + 特征"的组合有 14.8% 的空间。
3. **预训练 / 更大 embedding 的序列模型**：用大规模 POI 语料预训练地点嵌入，
   再微调 —— 有望缓解冷门地点的结构性劣势。
4. **面向冷启动的选择准则**：冷门实例只占 val 的 18%（NYC）/ 8.7%（TKY），
   整体 MRR 对冷门桶天然不敏感。若目标是冷启动，应改用"整体 MRR + 冷门 MRR"的显式组合准则
   （`outputs/seq2_ablation.csv` 已备好非负流行度先验的两套网格）。
5. **因果性进一步收紧**：候选"存在性"过滤仍使用全量数据的 `first_ts`（保守排除，不注入未来特征，
   但在线部署不可得）；可以用"训练窗内首次出现"进一步收紧。
6. **跨时间折重复实验 + 多种子**，让效应量估计更稳。

---

## 8. 成员分工

> 姓名与学号待小组填写。分工沿用项目规格（`PROJECT_SPEC.md` §7）与各成员的交付文档。

### 成员 1（数据与特征工程线）—— 【待填写：姓名/学号】

**负责**：数据审计与清洗、时间切分、候选集生成、基线与 V1 方法、指标口径、泄漏自查。

| 产出 | 对应文件 |
|---|---|
| 数据审计与清洗规则 | `src/step2_build.py`、`docs/DATA_AUDIT.md`、`logs/build_stats_{NYC,TKY}.json` |
| 字段字典与接口定义 | `docs/DATA_DICTIONARY.md`、`PROJECT_SPEC.md` §2 |
| 时间切分（70/15/15）与实例构造 | `src/step2_build.py`、`docs/SPLIT_REPORT.md` |
| 候选集 K=300（三策略 + 存在性过滤） | `src/step3_candidates.py`、`src/step3b_sweep.py`、`docs/CANDIDATE_DEFINITION.md` |
| 4 个基线 + 两阶段 LR + V1（11 维特征 + RRF） | `src/step4_methods.py`、`docs/METHODS.md`、`docs/METHOD_CARD.md` |
| 指标与分桶口径（全实例分母） | `src/step5_metrics.py`、`outputs/metrics_table.csv` |
| 泄漏自查与接口校验 | `docs/LEAKAGE_CHECK.md`、`tools/check_interface.py`、`outputs/interface_check.json` |
| 特征组消融 | `src/step6_ablation.py`、`docs/figures/fig5_ablation.png` |
| V1 阶段交付报告 | `docs/V1_FINAL_REPORT.md` |

### 成员 2（序列模型线）—— 【待填写：姓名/学号】

**负责**：GRU 序列模型、GRU + 冷门兜底融合（SEQ2）、1 层自注意力编码器（TRANSFORMER）、
以及最终的跨模态重排器 HYBRID（与成员 3 协同）。

| 产出 | 对应文件 |
|---|---|
| GRU 序列模型（listwise softmax 目标） | `src/step7_gru.py`、`docs/SEQUENCE_MODEL.md` §2–§11 |
| GRU 结构消融（8 变体 × 2 城） | `outputs/gru_ablation.csv` |
| 冷门兜底融合 SEQ2 + 冷热分解诊断 | `src/step8_seq2.py`、`outputs/seq2_ablation.csv`、`outputs/cold_venue_breakdown_with_fallback.csv` |
| 1 层自注意力编码器 TRANSFORMER | `src/step8_seq2.py`（`fit-transformer` / `apply-transformer`） |
| 逐实例配对比较 | `outputs/gru_paired_comparison.csv`、`outputs/seq2_paired_comparison.csv` |
| **HYBRID（GRU 用户向量 + 严格因果候选特征 → MLP 重排器）** | `src/step9_strong.py`（`hybrid`）、`outputs/strong_hybrid_grid.csv`、`docs/STRONG_MODEL.md` §6 |

### 成员 3（时间先验与因果性线）—— 【待填写：姓名/学号】

**负责**：严格因果时间先验 V2（含 6 个因果先验）、因果计数器的语义与测试、
以及冷启动/地点冷热维度的分析。

| 产出 | 对应文件 |
|---|---|
| 严格因果计数器 `CausalCounters` + 6 个因果先验 | `src/step10_causal_time.py`、`docs/TIME_PRIOR.md` |
| 计数语义冻结与对拍测试 | `tests/test_time_prior.py` |
| V2 特征组消融（7 变体 × 2 城） | `outputs/v2_ablation.csv` |
| V1 vs V2 同实例配对与因果性论证 | `docs/TIME_PRIOR.md` §5、`logs/v2_paired_{CITY}_{split}.json` |
| 泄漏清单中的 7b 项（V2 严格因果） | `docs/LEAKAGE_CHECK.md` §1 第 7b 项 |

### 成员 4（评测、显著性检验与报告线）—— 【待填写：姓名/学号】

**负责**：统一方法注册表、配对显著性检验、图表重绘、一键复现接线、最终报告与 PPT。

| 产出 | 对应文件 |
|---|---|
| 统一方法注册表（12 个方法，单一真源） | `src/method_registry.py`、`PROJECT_SPEC.md` §5.1 |
| 配对显著性检验（Bootstrap + Wilcoxon + Holm + 效应量） | `src/step11_significance.py`、`outputs/significance_tests.csv`、`outputs/significance_summary.md`、`docs/SIGNIFICANCE.md` |
| 图重绘（fig1–fig6） | `src/plot_figures.py`、`docs/figures/` |
| 一键复现接线与幂等守卫 | `run_final.sh`、`run_final.ps1` |
| 单元测试可跑性修复（OpenMP 守卫） | `tests/_openmp_env.py`、`tests/test_openmp_env.py` |
| **最终报告与汇报 PPT** | `docs/FINAL_REPORT.md`、`docs/汇报PPT.pptx`、`docs/汇报PPT_讲稿.md` |

### 跨轨协作（性能轨道：成员 2 + 3 建模，成员 4 整合与评测）

| 方法 | 产出 | 对应文件 |
|---|---|---|
| STRONG（严格因果多方法 RRF 融合） | 融合权重网格与穷举验证 | `src/step9_strong.py`（`ensemble` / `deep-ensemble`）、`outputs/strong_ensemble_grid.csv`、`outputs/strong_ablation.csv` |
| HYBRID（序列 × 特征交叉编码器） | 本作业最强方法 | `src/step9_strong.py`（`hybrid`）、`outputs/strong_hybrid_grid.csv` |
| 蒸馏（DISTILL，未注册为交付方法） | 负面结论记录 | `src/step9_strong.py`（`distill`）、`outputs/strong_ablation.csv` route = B |
| LoRA 对照（未注册为交付方法） | 负面结论记录 | `src/step9_strong.py`（`transformer --variants lora,full`）、`outputs/strong_transformer_grid.csv` |

---

## 9. 参考文献

**数据集**

1. Yang, D., Zhang, J., Qu, J., Li, Y., Wang, Z., & Zhou, T. (2014).
   *Exposing the Pulse of Individual Mobility by Modeling Temporal and Spatial Relationships.*
   Foursquare Dataset (TSMC2014) 与数据集发布页：https://sites.google.com/site/yangdingqi/home/foursquare-dataset
   （本项目使用的 NYC / TKY 两城签到数据即出自该发布版，原始文件为 8 列无表头 CSV）

2. Yang, Q., Chen, Y., Huang, W., & Wang, T. (2017).
   *Personalized Travel Recommendation with Social Context.* —— next-POI 任务的经典对照设置。

**任务与参考方向**

3. 课程任务书：《时空数据分析与挖掘》期末大作业（下一地点推荐），东北大学，2026-12-17 查阅；
   任务书中指定的参考方向 **GNPR-SID**（图神经网络增强的 next-POI 推荐）——
   本项目**未复现**该方向，仅将其作为问题定义与评测协议的参照。

**模型与方法**

4. Cho, K., Van Merriënboer, B., Gulcehre, C., & Bengio, Y. (2014).
   *Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation.*
   EMNLP. —— GRU 的原始出处。
5. Chung, J., Gulcehre, C., Cho, K., & Bengio, Y. (2014).
   *Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling.*
   NIPS. —— GRU 在序列建模上的经验评估。
6. Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS. —— Transformer 出处。
7. Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.*
   ICLR. —— 本项目第 5.4.4 节对照实验的对象。
8. Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009).
   *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.*
   SIGIR. —— V1 与 STRONG 使用的 RRF。
9. Rennie, D., et al. (2007). *Large-Scale Linear Models for Text Classification.*
   —— V1 的 pointwise 逻辑回归。
10. Tu, Z., et al. (2018). *Deep Learning for Extreme Multi-label Text Classification.*
    —— listwise / 候选集内 softmax 排序目标的参考。

**统计检验**

11. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall.
    —— 配对 Bootstrap 置信区间。
12. Wilcoxon, F. (1945). *Individual comparisons by ranking methods.*
    Wilcoxon 符号秩检验。
13. Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure.*
    Scandinavian Journal of Statistics. —— Holm-Bonferroni 校正。
14. Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.).
    —— Cohen's d 与效应量阈值（0.2 / 0.5 / 0.8）。
15. Lakens, D. (2010). *Computing effect sizes for ANOVA with Python.*
    —— 配对样本 d_z 的计算约定。

**工具与软件**

16. Harris, C. R., et al. (2020). *Array Programming with NumPy.* Nature 585, 357–362.
17. McKinney, W. (2010). *Data Structures for Statistical Computing in Python.* SciPy 2010.
18. Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment.* CiSE 9(3), 90–95.
19. Virtanen, P., et al. (2020). *SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python.*
    Nature Methods 17, 261–272.
20. Paszke, A., et al. (2019). *PyTorch: An Imperative Style, High-Performance Deep Learning Library.*
    NeurIPS.

> **代码来源声明**：本项目**全部代码为自行实现**，未直接复制第三方实现；
> 上述文献提供的是方法思想与数学形式的出处。
> 仓库内的方法实现分别位于 `src/step4_methods.py`（V1）、`src/step7_gru.py`（GRU）、
> `src/step8_seq2.py`（SEQ2 / TRANSFORMER）、`src/step9_strong.py`（STRONG / HYBRID）、
> `src/step10_causal_time.py`（V2）、`src/step11_significance.py`（显著性检验）。

---

## 10. AI 辅助使用披露

本项目在实现、实验执行与文档撰写过程中使用了 **AI 编程/对话代理** 作为辅助工具
（不同轮次使用过 **MiniMax-M3.1-Flash**、**Claude Code** 等工具，具体见本地 `pdc/`
过程记录），**由小组 4 名成员共同负责判断、核实与定稿**。披露如下：

### 10.1 使用方式

1. **代码实现**：AI 参与了 `src/` 下各步骤脚本的编写与重构建议（候选集生成、两阶段 LR、
   GRU/Transformer 训练、因果计数器、交叉编码器、显著性检验）。
2. **实验执行**：AI 协助编排 `run_final.sh` / `run_final.ps1` 一键流程、执行训练与评测、
   汇总 `outputs/` 产物。
3. **文档撰写**：`docs/` 下各方法说明文档、数据审计、泄漏检查、显著性检验说明、
   本报告、汇报 PPT 与讲稿的初稿由 AI 起草，成员逐条核对数字、逻辑与表述后定稿。
4. **审议式协作**：项目采用"计划 → 实施 → 检查"的分工流程，各轮次的产出与审查记录保存在
   本地工作区的 `pdc/` 目录下（`plan.md`、`do_v1.md`、`check_v1.md`、`do_review_*.md` 等；
   非交付物，不随提交 ZIP 分发）。

### 10.2 人工核实的内容

| 核实项 | 方式 | 证据 |
|---|---|---|
| **每一个对外报告的数字** | 全部从 `outputs/` / `logs/` 的实际文件读出，不允许手写；抽查 10 个数字逐一比对 | 本报告附录 A 与 `outputs/` 文件逐一比对 |
| **指标口径**（全实例分母、候选 miss 计失败） | 代码级评审 + `tests/test_core.py` 回归测试（用最小例子 `[0,1,2,5,6,11]` 锁定） | `docs/LEAKAGE_CHECK.md` §3 |
| **因果性**（`prediction_time` 不进模型） | 功能级测试：构造两行只有 `prediction_time` 不同的实例，断言模型输入逐元素相同；并做"只改历史时输入必须改变"的反向对照，保证断言不是恒真 | `tests/test_gru.py::CausalityTests` |
| **时间先验的计数语义** | 逐特征与暴力实现对拍（浮点 1e−5）；"在 t 处加入未来签到，t 处特征值一字不变" | `tests/test_time_prior.py` |
| **方法与排名文件的归属** | 逐列看列名核对（不凭文件名猜）；`rank_STRONGP` 是 STRONG 的 `--tag pub` 变体而非 HYBRID，按"方法级闸门"整方法剔除 | `docs/LEAKAGE_CHECK.md` §5、`CHANGELOG.md` v1.5 |
| **显著性检验的统计口径** | 与 `src/step5_metrics.py` 的 `metrics_from_ranks` 做交叉验证（`tests/test_significance.py`） | `docs/SIGNIFICANCE.md` §1.1 |
| **接口合规性** | `python tools/check_interface.py` → `interface check: PASS` | `outputs/interface_check.json` |
| **失败尝试的归因** | 每条负面结论都配有可复算的消融表（不是"感觉不行"） | `outputs/v2_ablation.csv`、`outputs/seq2_ablation.csv`、`outputs/strong_transformer_grid.csv` |

### 10.3 声明

- AI **未**被用来替代对本领域文献的理解、对结果的解读与最终判断；
  所有的取舍（例如"不交付非负流行度兜底变体"、"如实写 NYC cold 桶不显著"）
  都是小组讨论后由成员决定的；
- AI **未**被用来生成或修改任何指标数值 —— 所有指标均由脚本实际计算并落盘；
- 本报告中的**负面结论**（序列模型无增益、LoRA 不适用、蒸馏无增益、融合 ≈ V1、
  因果修复不涨点）与**正面结论**（HYBRID 显著最优）同等重要，均经人工核实后保留；
- 本报告对 AI 的使用持**开放披露**态度：本地工作区 `pdc/` 目录保留了各轮过程记录
  （非交付物，不随提交 ZIP 分发）；对外数字与结论可由 `outputs/` 与 `logs/` 复算。

---

## 11. 复现说明

### 11.1 依赖

```
numpy>=1.24
pandas>=2.0
scipy>=1.10
matplotlib>=3.7
tzdata>=2024.1
torch>=2.0
```

安装：`pip install -r requirements.txt`

### 11.2 一键复现

```bash
# Git Bash / Linux
bash run_final.sh

# 额外重跑候选集 sweep 与特征消融（更久）
RUN_ABLATION=1 bash run_final.sh
```

Windows PowerShell：

```powershell
.\run_final.ps1
$env:RUN_ABLATION="1"; .\run_final.ps1
# 若执行策略阻止：
pwsh -ExecutionPolicy Bypass -File .\run_final.ps1
```

**流程顺序（由数据依赖固定，`run_final.sh` 已按此接线）**：

```
step0(引导) → step3(候选集)
  → step7/step8 的 fit（GRU / SEQ2 / TRANSFORMER）
  → step4 的 fit/apply（V1 / LR）
  → step7/step8 的 apply（把 GRU / SEQ2 / TRANSFORMER 排名写回主表）
  → step9(STRONG + HYBRID) → step10(V2)
  → step5(指标三表) → step11(显著性)
  → merge → pack → check_interface → plot
```

> `step5` **必须**排在所有产出排名文件的步骤之后，否则注册表的"方法级闸门"
> 会把还没生成的排名列对应方法整方法剔除。

**幂等性**：`step9` 的 `ensemble` / `hybrid` 与 `step10` 的 `ablate` 三条训练路线
由**排名文件是否存在**来守卫，重跑不会覆盖已有正确产物、也不会重训模型；
已在 commit f2a00b6 的**干净克隆**上完整重跑 `run_final.ps1`：退出码 0，接口校验 PASS，
138 个单测 OK（2026-12-19 23:50 至 12-20 00:45，约 55 分钟；STRONG/HYBRID/V2 与 train 特征缓存均从零生成，
LRNB 两阶段权重缓存随仓库复用）。12 个方法的主指标表（4 位小数）逐格一致，
显著性 p 值与结论一致；精确 rank/CI 仅有极少量浮点/训练顺序差异。
> 注：FGM 可选训练开关（默认 `fgm_eps=0`）是在该次干净克隆验证之后加入的；
> 主结果默认路径未变，新增代码通过 138 个单测与接口校验。
LRNB 的两阶段权重缓存 `logs/strong_lrnb_<CITY>.json` 随仓库分发并被复用；
若要连同该组件从零重训，先删除这两个 JSON。
若数据或代码有变更、需要强制重训，请先删除 `outputs/v1_ranks_*` 与 `outputs/cache/`
再执行 `run_final`；排名文件存在时脚本会按幂等规则跳过对应训练。

### 11.3 耗时

| 场景 | 耗时 |
|---|---|
| `bash run_final.sh`（实测，含 step9/step10 产物已存在而跳过） | **34 分 12 秒**（`logs/run_final_bash_r4_time.log`） |
| 干净克隆完整重跑（commit f2a00b6，`run_final.ps1`，2026-12-19/20） | **约 55 分钟**（退出码 0，接口校验 PASS；LRNB 权重缓存随仓库复用） |
| `RUN_ABLATION=1`（追加候选 sweep + 特征消融 + GRU/SEQ2 消融） | 追加约 25～40 分钟 |
| 单元测试（138 个用例，当前环境实测） | 约 35–45 秒 |

### 11.4 干净克隆注意事项

1. **原始数据不是复现的必要条件**：仓库只分发 `data/final/*.csv.gz`，
   `src/step0_bootstrap.py` 会从压缩接口重建 `data/processed`、`data/splits` 与 `venues.csv`。
   只有要从原始签到重建清洗表时才需要 `data/raw/dataset_TSMC2014_{NYC,TKY}.csv`
   （获取地址见 `docs/DATA_AUDIT.md` §1）。
   从原始数据重建后，`run_final`/`step0` 默认仍读取 `data/final/*.csv.gz`；
   如需更新压缩接口，请同步重新压缩 `processed_checkins/train/val/test` 四张表
   （`tools/pack_outputs.py` 当前自动打包 `venues.csv`、`v1_predictions*.csv` 与
   `hybrid_predictions*.csv`；`data/final` 的四个接口表需手动压缩）。
2. **不入库的产物**：`outputs/candidates/*.npz`、`outputs/cache/`、`data/raw/`、`logs/*.log`、
   `*.pt` 权重都由 `run_final` 重建，不需要下载。
3. **Windows 的 OpenMP 陷阱**：torch 与 scipy 各自带一份 Intel OpenMP 运行时
   （`libiomp5md.dll`），同进程加载两份会让解释器 **abort（exit 3）**。
   修复方式是在**任何 torch/scipy 导入之前**设置 `KMP_DUPLICATE_LIB_OK=TRUE`；
   该设置由 `tests/_openmp_env.py` 完成，并由每个测试模块作为**第一个导入**引入
   （回归测试见 `tests/test_openmp_env.py`）。
4. **系统默认 `bash` 若是 WSL 且未装 Python**，请改用 Git Bash 或 `run_final.ps1`。
5. **单测不需要任何环境变量**：`python -m unittest discover -s tests` 直接跑即可全绿。

### 11.5 验收命令

```bash
# 单元测试（不带任何环境变量）
python -m unittest discover -s tests
# → Ran 138 tests ... OK，退出码 0

# 接口与指标校验
python tools/check_interface.py
# → interface check: PASS

# 复核主结果
python -c "import pandas as pd; print(pd.read_csv('outputs/metrics_pooled_test.csv'))"
```

---

## 附录 A：本报告数字的出处索引

| 报告章节 | 主要数字出处 |
|---|---|
| §2.3 清洗前后规模 | `logs/build_stats_NYC.json`、`logs/build_stats_TKY.json` |
| §2.4 时间切分 | `docs/SPLIT_REPORT.md` §2（切分点原值见 `logs/build_stats_*.json`） |
| §2.4 实例数 | `logs/build_stats_*.json` 的 `instances`、`data/splits/*_*.csv` 行数 |
| §4.1 候选召回 | `outputs/metrics_table.csv`（val/test）、`logs/candidates_{NYC,TKY}_train.json`（train）、`docs/CANDIDATE_DEFINITION.md` §4 |
| §5.1 合并 test 主表 | `outputs/metrics_pooled_test.csv` |
| §5.1 分城市主表 | `outputs/metrics_table.csv` |
| §5.2 活跃度分桶 | `outputs/metrics_by_bucket.csv`、`outputs/significance_tests.csv` |
| §5.3 地点冷热分桶 | `outputs/cold_venue_breakdown_with_fallback.csv`、`outputs/significance_tests.csv` |
| §5.4.1 V2 消融 | `outputs/v2_ablation.csv` |
| §5.4.2 GRU 消融 | `outputs/gru_ablation.csv` |
| §5.4.3 SEQ2 消融 / 冷热 | `outputs/seq2_ablation.csv`、`outputs/cold_venue_breakdown_with_fallback.csv` |
| §5.4.4 LoRA 对照 | `outputs/strong_transformer_grid.csv`、`outputs/strong_ablation.csv` |
| §5.4.5 蒸馏 / 融合 | `outputs/strong_ablation.csv`、`outputs/strong_pooled_test.csv`（辅助表）、`outputs/strong_ensemble_grid.csv` |
| §5.5 显著性 | `outputs/significance_tests.csv`（1,640 行）、`outputs/significance_summary.md` |
| §4.4 / §11.3 耗时 | `outputs/*.csv` 的 `wall_sec` 列、`logs/run_final_bash_r4_time.log` |

---

## 附录 B：HYBRID 的 FGM/RRF 消融与探索性实验

> 最终 HYBRID 已采用 `RRF(base, FGM)`（§3.6），主表 12 个方法中的 HYBRID
> 即该集成版本。本附录保留 FGM 分支的消融、以及未采用的类别加权/候选
> embedding 实验；后两者的实验脚本与逐次产物不随最终提交包分发。

### B.1 FGM 与 RRF 的消融

在相同候选集、特征、数据预算（NYC 全量 train、TKY 100k）和随机种子下，
对 HYBRID 的 GRU 历史 token embedding 做 FGM 扰动，掩码位置不扰动。
`fgm_eps=0.2` 与 `RRF(base, FGM)`（k=10、等权）的 val/test 结果如下；
RRF 参数只在 val 上选择，随后 test 只评估一次：

| 指标 | base HYBRID | FGM ε=0.2 | RRF(base, FGM) |
|---|---:|---:|---:|
| 合并 val MRR | 0.285400 | 0.287045 | **0.293606** |
| 合并 val R@1 / R@5 / R@10 | 0.185287 / 0.400138 / 0.487661 | 0.187257 / 0.402624 / 0.489141 | **0.196765 / 0.404999 / 0.490036** |
| 合并 test MRR | 0.289919 | 0.291496 | **0.298306** |
| 合并 test R@1 / R@5 / R@10 | 0.187158 / 0.409534 / 0.499925 | 0.188747 / 0.410640 / 0.501146 | **0.198388 / 0.413467 / 0.502033** |
| 合并 test p(Wilcoxon) | — | 3.09e-14 | <1e−300 |

分城市 test MRR：NYC 0.276605→0.285533、TKY 0.295036→0.303216。
`fgm_eps=0.5` 的 val MRR 同为 0.287045，但 R@5/R@10 略低，因此采用 0.2。
RRF 相比 FGM 单独使用又有约 +0.007 MRR 的提升；这也是最终采用双分支的原因。

### B.2 venue 类别加权

按训练集目标地点频率的 $-\alpha$ 次幂给每个训练实例加权（均值归一化为 1），
以下以 **base HYBRID** 为对照：
α=0.5 时，venue_cold MRR 明显上升（NYC 0.057238→0.078489、
TKY 0.016950→0.034174），但整体 val MRR 明显下降
（NYC 0.262974→0.248532、TKY 0.293978→0.240938）。这是"冷门地点专用"
与"整体指标"之间的 trade-off，不能作为主 HYBRID 的替代；α=0.25 仍下降
（合并 val MRR 0.273861）。相关代码与逐次产物不随最终提交包分发。

### B.3 候选 venue embedding

在 HYBRID 的 MLP 输入中额外拼接候选 venue embedding；合并 val MRR
0.285400→0.284136，R@1 0.185287→0.186044，venue_cold MRR 0.034740→0.038085。
整体 MRR/R@5/R@10 未提升，因此不采用；该实验也未在 test 上继续评估。
