# 序列模型（GRU）方法说明 — 下一地点推荐

> 成员 2 交付（R1 / T1）。本文件是 `src/step7_gru.py` 的配套方法文档。
> 文中出现的每一个数字都来自 `outputs/` 与 `logs/` 下由脚本实际运行产生的文件，
> 没有手写或估算值。成员姓名/学号：`【待填写】`。

---

## 1. 问题与动机

V1（成员 1）是一个**手工特征 + 两阶段逻辑回归 + 排序融合**的模型：它为每个候选地点构造 11 维
统计特征（频次、新近度、时序频次、空间邻近、流行度、时段一致、品类一致、个人占比、
top1 指示、热度对数、地点×时段先验 `tbin`），用 LR 打分，再与 TF 基线做 RRF 融合。

V1 的特征里**没有**"用户刚去过哪、去过几次、多久没去"这类**顺序敏感**的建模：
频次与新近度是**集合统计量**，对签到序列的顺序不敏感。因此我们提出的假设是：

> **把用户的签到序列显式地建模为序列（GRU），可以捕捉到手工特征捕捉不到的顺序/转移模式。**

本轮实现这个假设，并给出**诚实的验证结论**（见第 10 节）：在冻结的候选集与统一口径下，
纯序列模型在本数据集上**没有超过** V1，第 9 节进一步说明其中有一部分差距来自
"学习式地点嵌入"对冷门地点的结构性劣势，而不是建模能力的差距。

---

## 2. 模型结构与公式

模型实现见 `src/step7_gru.py` 的 `GRURanker`。

### 2.1 输入

对实例 $i$，取用户最近 $L$ 条历史签到（$L \le 30$，**本轮 $L=30$**——在 val 上选出，
见第 8 节消融表 `hist_len10` < `hist_len20` < `base`(=30)）：

* 地点序列 $v^{(i)} = (v^{(i)}_1, \dots, v^{(i)}_{m_i})$，$v^{(i)}_j$ 为 `venue_index`（城市内编号）；
* 时间序列 $t^{(i)} = (t^{(i)}_1, \dots, t^{(i)}_{m_i})$，$t^{(i)}_j$ 为 epoch 秒，$t^{(i)}_{m_i} = \texttt{query\_time}$。

$m_i = \min(\texttt{hist\_len}, L)$。序列**按时间非降序**排列（最近的在最后），
不足 $L$ 的部分在**尾部**补零（right padding）。

### 2.2 时间间隔特征（可选通道，本轮**未启用**）

相邻两项的时间差

$$\Delta t^{(i)}_j = t^{(i)}_j - t^{(i)}_{j-1},\quad j \ge 2,\qquad \Delta t^{(i)}_1 = 0$$

映射到桶（对数尺度，1 周为上界，桶 0 保留给"首项/未知"）：

$$b^{(i)}_j = \min\Big(1 + \Big\lfloor \tfrac{\log(1+\Delta t^{(i)}_j)}{\log(1+604800)} \cdot 14 \Big\rfloor,\ 15\Big),\quad \Delta t > 0$$

该通道在代码里完整实现（`use_time_gap`），**但按 val 上的模型选择结果，本轮交付的模型没有启用它**
（见第 8 节消融表：启用时间间隔编码在两城 val 上都略差）。通道保留，供 R2 的第二条路线使用。

### 2.3 编码器

$$\tilde e^{(i)}_j = E_v\big[v^{(i)}_j\big] + E_\Delta\big[b^{(i)}_j\big] \quad(\text{未启用时间通道时 } E_\Delta \text{ 恒为 } 0)$$

$$h^{(i)} = \mathrm{GRU}\big(\tilde e^{(i)}_1, \dots, \tilde e^{(i)}_{m_i}\big)_{m_i}
\;\in\; \mathbb{R}^{d}$$

GRU 为 1 层、隐藏维 $d$（本轮 $d=64$）。因为 GRU 是**因果编码器**且补零在**尾部**，
读取第 $m_i$ 步的隐状态即等价于对变长序列做 packing，**补零不会污染有效步**（有单测覆盖）。

### 2.4 打分

候选集合内的第 $k$ 个地点 $c_k$ 的得分是点积：

$$s^{(i)}_k = \big\langle h^{(i)},\ E_v[c_k] \big\rangle$$

历史侧与候选侧**共享同一张地点嵌入表** $E_v \in \mathbb{R}^{V \times d}$（$V$ = 城市内地点数）。

### 2.5 训练目标（listwise softmax）

对每个训练实例，在其 $\le 300$ 个候选上做 softmax 交叉熵（无效候选置 $-\infty$）：

$$\mathcal{L} = -\sum_{i \in \mathcal{T}} \log \frac{\exp\big(s^{(i)}_{k^*_i}\big)}{\sum_{k=1}^{K_i}\exp\big(s^{(i)}_k\big)}$$

其中 $k^*_i$ 是真值在候选集中的位置。

---

## 3. 数据与实例构造

* 序列与时间来自 `data/splits/{CITY}_{split}.csv` 的 `hist_sequence` / `hist_times`；
* 候选集来自 `outputs/candidates/{CITY}_{split}.npz`（冻结的 $K=300$），字段 `cand`（扁平）+
  `ptr`（指针），真值位置由 `true`（`venue_index`）在候选中的位置确定；
* 逐行对齐已在 `src/step4_methods.py: load_split()` 中以断言固化，本脚本另外再断言一次
  （`split` 的 `true_location` 与 npz 的 `true` 逐元素相等）；
* 城市内编号（`venue_index` 只在城市内唯一）→ **每城一张独立的嵌入表**
  （NYC $V=38333$、TKY $V=61858$）。

---

## 4. 因果性论证（红线）

1. 模型输入只有 $v^{(i)}$ 与 $t^{(i)}$，二者全部 $\le \texttt{query\_time}$（末项恰等于
   `query_time`）。`data/final/*.csv.gz` 的口径由 `tests/test_core.py` 与
   `tests/test_gru.py` 断言。
2. **`prediction_time` 从未进入模型**：它只出现在
   (a) 时间切分（step0/step2），(b) 评价与排名对齐。构造输入张量的函数
   `align_histories()` / `gap_bucket()` 的签名里没有任何目标时刻参数。
   `tests/test_gru.py::CausalityTests` 的功能级护栏（修订后，见"修订说明"）：
   * `test_model_input_is_independent_of_prediction_time`：夹具里构造**两行**实例，
     两行**只有 `prediction_time` 不同**，断言两行的 `venues` / `gaps` / `lengths`
     **逐元素相同**（比较的是两行之间，不是同一份文件加载两次）；
   * `test_the_comparison_above_has_teeth`：反向对照——只改**历史**时模型输入**必须**改变，
     保证上面的相等断言不是恒真的空转；
   * `test_encoder_output_is_independent_of_prediction_time`：两行的 GRU 隐状态相同；
   * `test_source_of_the_encoder_never_reads_the_target_time`：源码检查，
     覆盖 `align_histories`…`load_city_split` **以及 `GRURanker` 整段**，
     两段源码都不出现 `prediction_time`。
3. 时间间隔与时段特征（若启用）只依赖 $\le \texttt{query\_time}$ 的历史；
   本轮交付的模型按 val 的选择结果**未启用**该通道（见第 8 节）。
4. **没有引入任何"未来"信息**：候选集本身由 step3 在冻结规则下生成，
   与 `query_time` 严格因果一致（地点必须满足"全局首次出现 $\le t$"）。

---

## 5. 口径声明（与 V1 的关系）

* **本 GRU 未使用 `tbin`（地点 × 时段先验）**，也**未使用 V1 的任何手工特征**
  （`pop` / `spatial` / `cat` / `freq` / `rec` / `trans` / `time` / `share` / `top1` / `hg` 全部未用）。
  本轮 GRU 是**纯序列模型**。
* 因此本轮**没有**冷门地点兜底分（fallback）——兜底属于成员 2 的第二阶段（R2，
  "序列 + V1 特征融合"路线），会在 R2 用 `pop`/`spatial`/`cat` 三列实现并**显式丢弃 `tbin`**。
* 评测口径与其它方法完全一致：同一份候选集、同一批实例、**全实例分母**；
  真值不在候选集 → `rank = 0` → 在 Recall@k / MRR 中**计为失败**。

---

## 6. 训练配置、采样策略与实测耗时

| 项 | NYC | TKY |
|---|---|---|
| 嵌入维度 / 隐藏维 / GRU 层数 | 64 / 64 / 1 | 64 / 64 / 1 |
| 历史长度 $L$ | 30 | 30 |
| 时间间隔编码 | 否（通道已实现，按 val 选择未启用，见第 8 节） | 否（同左） |
| batch / 优化器 / 学习率 | 256 / Adam / 1e-3 | 256 / Adam / 1e-3 |
| epoch | 4 | 4 |
| 随机种子 | 20261217 | 20261217 |
| 训练实例（train split 全量） | 155,194 | 393,422 |
| 其中真值在候选集内（实际用于训练） | 102,453 | 289,711 |
| 剔除（真值不在候选集，见第 7 节） | 52,741 | 103,711 |
| **采样策略** | **全量，未降采样** | **全量，未降采样** |
| 训练墙钟 | 213.7 s | 1,182.6 s |
| val 推理 | 8.0 s | 21.0 s |
| test 推理 | 7.4 s | 20.8 s |
| **训练 + 推理合计** | **229.1 s** | **1,224.4 s** |

两城合计 1,453.5 s（≈24 分钟），仍低于课程任务书"单城 ≤ 30 分钟（CPU）"的上限
（NYC 3.8 分钟、TKY 20.4 分钟），因此**没有**做任何降采样、降 epoch 或降维度的缩减。
硬件：Windows 11 / CPU only（torch 2.14.1+cpu，14 线程）。
> 注：以上是**修订轮**（r1）重新训练时的实测值。当时机器处于高负载/多次休眠状态，
> 同一份代码在首轮（空闲时）实测为 NYC 56.7 s / TKY 168.5 s，即本轮机器比首轮慢约 4 倍；
> 两组数字都远低于 30 分钟上限，**模型权重与排名结果逐字节相同**（见"修订说明"）。

超参选择纪律：epoch 数、嵌入维度、历史长度、是否使用时间间隔编码等**全部在 val 上选择**
（见第 8 节消融表），**test 只报一次**。

> 幂等：`logs/gru_config_{CITY}.json` 记录 `config_hash = sha256(配置 + 种子 + 本文件源码哈希)`。
> 再次 `fit` 时若哈希一致且权重文件 `outputs/cache/gru/{CITY}_model.pt` 存在，
> 直接打印 `[skip] GRU {CITY} config unchanged` 并跳过重训；哈希变化则重训并覆盖。

---

## 7. 负样本处理与"真值不在候选集"的实例

* **负样本** = 同一实例候选集内的其余地点（最多 299 个），listwise softmax 的分母。
* **真值不在候选集的实例无法构造正例**，因此**在训练阶段整体剔除**：
  NYC 剔除 52,741 / 155,194 = **34.0%**，TKY 剔除 103,711 / 393,422 = **26.4%**
  （剔除数量与比例记录在 `logs/gru_config_{CITY}.json` 与 `logs/gru_history_{CITY}.json`）。
* 这些实例在**推理阶段照常打分**，按统一口径记 `rank = 0` 并计为失败
  （因此 GRU 的 `candidate_recall` 与其它方法完全相同：NYC test 0.7030、TKY test 0.7636）。

---

## 8. 消融结果

消融**只在 val 上评估**，写入 `outputs/gru_ablation.csv`；权重只落
`outputs/cache/gru/ablate/`，**不触碰**默认权重、`logs/gru_config_*.json`、
`logs/gru_history_*.json` 与任何排名文件。

变体（均以最终配置 `d=64, L=30, 1 层 GRU, 无时间间隔通道, 4 epoch` 为基准改一项）：

| 变体 | 改动 | 想验证什么 |
|---|---|---|
| `base` | — | 基准（= 交付的模型配置） |
| `with_time_gap` | 打开时间间隔编码 | 时间间隔特征有没有用 |
| `epochs12` | epoch 4 → 12 | 训练更久是否更好（过拟合） |
| `no_history` | 编码器退化为一个可学习的全局向量 | **序列信息本身贡献了多少** |
| `emb32` | 嵌入维度 64 → 32 | 维度的影响 |
| `emb128` | 嵌入维度 64 → 128 | 维度的影响 |
| `hist_len10` | 历史长度 30 → 10 | 历史长度的影响 |
| `hist_len20` | 历史长度 30 → 20 | 历史长度的影响 |

（数据来自 `outputs/gru_ablation.csv`，全部为 **val** 上的全实例口径；
`n_train_used` 为实际参与训练的实例数，**所有变体都是全量训练，没有降采样**；
最慢的变体是 TKY `epochs12` 的 493.7 s，远低于单城 30 分钟上限。）

| city | variant | emb_dim | hist_len | use_time_gap | n_epochs | n_train_used | wall_sec (s) | val R@1 | val R@5 | val R@10 | val MRR |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NYC | `base` | 64 | 30 | 否 | 4 | 102,453 | 64.4 | 0.1102 | 0.2373 | 0.2948 | 0.1747 |
| NYC | `with_time_gap` | 64 | 30 | 是 | 4 | 102,453 | 54.0 | 0.1086 | 0.2339 | 0.2931 | 0.1722 |
| NYC | `epochs12` | 64 | 30 | 否 | 12 | 102,453 | 157.3 | 0.0963 | 0.2345 | 0.3015 | 0.1658 |
| NYC | `no_history` | 64 | 30 | 否 | 4 | 102,453 | 23.6 | 0.0317 | 0.1142 | 0.1727 | 0.0804 |
| NYC | `emb32` | 32 | 30 | 否 | 4 | 102,453 | 39.0 | 0.1108 | 0.2244 | 0.2739 | 0.1692 |
| NYC | `emb128` | 128 | 30 | 否 | 4 | 102,453 | 97.5 | 0.1057 | 0.2350 | 0.2910 | 0.1702 |
| NYC | `hist_len10` | 64 | 10 | 否 | 4 | 102,453 | 35.3 | 0.0981 | 0.2114 | 0.2645 | 0.1561 |
| NYC | `hist_len20` | 64 | 20 | 否 | 4 | 102,453 | 45.3 | 0.1072 | 0.2305 | 0.2860 | 0.1702 |
| TKY | `base` | 64 | 30 | 否 | 4 | 289,711 | 174.2 | 0.1191 | 0.2869 | 0.3583 | 0.2004 |
| TKY | `with_time_gap` | 64 | 30 | 是 | 4 | 289,711 | 181.3 | 0.1184 | 0.2832 | 0.3545 | 0.1988 |
| TKY | `epochs12` | 64 | 30 | 否 | 12 | 289,711 | 493.7 | 0.1082 | 0.2697 | 0.3478 | 0.1882 |
| TKY | `no_history` | 64 | 30 | 否 | 4 | 289,711 | 79.0 | 0.0268 | 0.1066 | 0.1714 | 0.0759 |
| TKY | `emb32` | 32 | 30 | 否 | 4 | 289,711 | 121.5 | 0.1178 | 0.2765 | 0.3459 | 0.1958 |
| TKY | `emb128` | 128 | 30 | 否 | 4 | 289,711 | 317.5 | 0.1228 | 0.2847 | 0.3556 | 0.2020 |
| TKY | `hist_len10` | 64 | 10 | 否 | 4 | 289,711 | 116.1 | 0.1068 | 0.2529 | 0.3223 | 0.1802 |
| TKY | `hist_len20` | 64 | 20 | 否 | 4 | 289,711 | 143.0 | 0.1156 | 0.2761 | 0.3460 | 0.1942 |

**读法（全部如实记录，含负面结果）**：

| 结论 | 证据 |
|---|---|
| **序列信息是性能的主要来源** | `no_history` 把编码器换成一个可学习的全局向量后，NYC val R@1 从 0.1102 掉到 **0.0317**、MRR 从 0.1747 掉到 **0.0804**；TKY 同样从 0.1191/0.2004 掉到 **0.0268/0.0759**。即约 3~4 倍的差距来自"用户序列"本身，而不是一个全局地点先验。 |
| **时间间隔编码在本数据上没有增益（负面结果）** | `with_time_gap` 在两城 val 上都略差（NYC R@1 0.1086 vs 0.1102；TKY 0.1184 vs 0.1191）。因此最终交付的模型**没有启用**该通道（通道代码保留，供 R2 使用）。 |
| **历史越长越好** | `hist_len10` < `hist_len20` < `base`(=30)，两城一致（NYC R@1 0.0981 < 0.1072 < 0.1102）。 |
| **训练更久会过拟合** | `epochs12` 两城都更差（NYC val R@1 0.0963、TKY 0.1082）：训练 loss 在 12 个 epoch 内**持续下降**——NYC 从 **3.7635 (ep4) → 2.6869 (ep12)**、TKY 从 **3.7847 (ep4) → 3.0008 (ep12)**，但两城 val 指标同时下降。loss 曲线取自本轮消融运行日志 `logs/s7_gru_ablate.log`（本地日志，按 `.gitignore` 不入库；`src/step7_gru.py ablate` 已改为把 loss 曲线写进 `outputs/gru_ablation.csv` 的 `loss_curve` 列，后续重跑即可落盘），交付模型自身的 loss 曲线在入库文件 `logs/gru_history_{CITY}.json`（NYC ep1~ep4 = 5.733523 / 4.500705 / 4.043264 / 3.763462，TKY = 5.063171 / 4.206807 / 3.950731 / 3.784703）。 |
| **嵌入维度 64 是两城的折中** | `emb32` 与 `emb128` 各有胜负：`emb128` 在 TKY val 上略好（R@1 0.1228 vs 0.1191），但在 NYC val 上明显更差（0.1057 vs 0.1102）；`emb32` 在 NYC 的 R@1 几乎持平（0.1108 vs 0.1102）但 R@5/MRR 更差。为保持两城同一配置、且 NYC 的损失更大，交付配置取 **d=64**。 |

（本轮只跑了单种子，因此表中 1% 量级的差异不能当作可靠信号；上面只对**量级明显**
的差异下了结论。）

---

## 9. 冷热地点诊断（真值地点的"冷热"分解）

### 9.1 口径（务必与 `metrics_by_bucket.csv` 区分）

| | `outputs/cold_venue_breakdown.csv` | `outputs/metrics_by_bucket.csv` |
|---|---|---|
| 分桶对象 | **地点**（真值地点在训练窗是否出现过） | **用户**（训练窗口签到数三分位） |
| 取值 | `venue_cold` / `venue_warm` | `cold` / `warm` / `hot` |
| `bucket_kind` | `venue_freshness` | （用户活跃度） |

**两套分桶含义不同、数字不可互相引用。**

* `venue_cold` 判定：该实例的**真值地点在整个训练窗口内没有任何签到**。
  训练窗出现过的地点集合取自 `data/processed/processed_{CITY}.csv` 中
  `split_window == "train"` 的 `venue_index` 集合（NYC 31,162 / 38,333 个地点；
  TKY 51,075 / 61,858 个地点；对应冷门地点 NYC 7,171 个、TKY 10,783 个）。
* 指标口径：分母 = 该桶的**全部实例**（候选未命中记 `rank=0` 计为失败），
  与 `metrics_by_bucket.csv` 一致；`n_candidate_hit` 为该桶内真值命中候选集的实例数。
* `split` 列同时给出 val 与 test，**报告引用以 test 为准**。

完整表（7 种方法 × 2 城 × 2 split × 2 桶 = 56 行）在 `outputs/cold_venue_breakdown.csv`，
下面是 **test** 的关键行（val 行见该文件）：

| city | venue_group | n | n_candidate_hit | method | recall@1 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| NYC | venue_cold | 6,470 | 2,844 | FREQ | 0.0164 | 0.1244 | 0.2011 | 0.0723 |
| NYC | venue_cold | 6,470 | 2,844 | TF | 0.0167 | 0.1224 | 0.1957 | 0.0716 |
| NYC | venue_cold | 6,470 | 2,844 | V1 | 0.0192 | 0.1246 | 0.1921 | 0.0733 |
| NYC | venue_cold | 6,470 | 2,844 | **GRU** | **0.0325** | **0.0808** | **0.1096** | **0.0609** |
| NYC | venue_warm | 25,153 | 19,386 | V1 | 0.1899 | 0.4191 | 0.5238 | 0.2967 |
| NYC | venue_warm | 25,153 | 19,386 | **GRU** | **0.1245** | **0.2613** | **0.3270** | **0.1942** |
| TKY | venue_cold | 7,683 | 2,290 | V1 | 0.0060 | 0.0329 | 0.0742 | 0.0275 |
| TKY | venue_cold | 7,683 | 2,290 | **GRU** | **0.0113** | **0.0357** | **0.0561** | **0.0273** |
| TKY | venue_warm | 74,587 | 60,530 | V1 | 0.1642 | 0.4052 | 0.5129 | 0.2765 |
| TKY | venue_warm | 74,587 | 60,530 | **GRU** | **0.1243** | **0.2918** | **0.3685** | **0.2071** |

### 9.2 结构性上限

以 NYC test 为例：

* 真值地点是**冷门地点**的实例共 6,470 个（占 test 的 20.5%），其中真值同时落在候选集内的
  **2,844 个 = test 的 8.99%**；TKY test 对应比例 **2.78%**。
* 这类地点**从未出现在任何训练候选集里**（实测：NYC 训练候选集中出现 0 次），
  因此它们的 `nn.Embedding` 行**收不到任何梯度**。实测确认：训练后冷门地点的嵌入行与
  `nn.Embedding` 的初始随机值**逐元素完全相同**（`max|Δ| = 0`，NYC 7,171 行 / TKY 10,783 行全部为 0），
  而训练窗内地点的行最大变化为 **1.0278（NYC）/ 1.5204（TKY）**
  （逐地点最大变化的均值：NYC 0.2290 / TKY 0.4379）。
* 也就是说：GRU 对冷门地点**没有任何学到的表示**，这些地点的得分完全由未被训练的随机嵌入决定。
  V1 用的 `pop` 特征走 `cum_day`（累计到 query 时刻），对冷门地点**是有信息的**。

**反事实检验**（用于说明冷门地点上的数字不是建模能力的证据）：
把冷门地点的**打分嵌入**替换为新的随机抽样（保持 GRU 隐状态不变）后，
NYC test 冷门命中实例（n = 2,844）上的 Recall@1 从 **7.38%** 掉到 **0.14% ~ 0.39%**
（随机水平 ≈ 1/300 = 0.33%）、Recall@5 从 **18.39%** 掉到 **2.11% ~ 3.13%**、
MRR 从 **0.138** 掉到 **0.024 ~ 0.030**（5 次抽样）。
即：**冷门地点上的 GRU 指标是由那一份未经训练的随机嵌入偶然决定的，不构成模型能力证据。**
逐次抽样的结果已落盘在 **`outputs/gru_cold_counterfactual.csv`**
（列 `city,split,trial,cold_hit_n,recall_at_1,recall_at_5,mrr`，
`trial = baseline` 为基线、`trial = rerandomised_0..4` 为 5 次重抽样），
由 `python src/step7_gru.py counterfactual` 一键重建。

**结论**：GRU 与 V1 的差距里，有一部分**不是建模能力差异**，而是"学习式地点嵌入"对冷门地点的
结构性劣势。
**本版 GRU 未做冷门兜底**（兜底属于成员 2 的第二阶段 R2），因此上述结构性劣势
在 V2/兜底版之前**仍然存在**。

---

## 10. 与 V1 的同实例配对结果

两城、val/test 均为**同一批实例**、同一份候选集、同一全实例分母（`outputs/metrics_table.csv`）。

| city | split | method | n | candidate_recall | recall@1 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| NYC | val | FREQ | 32,156 | 0.6727 | 0.1397 | 0.3408 | 0.4504 | 0.2373 |
| NYC | val | TF | 32,156 | 0.6727 | 0.1352 | 0.3374 | 0.4414 | 0.2331 |
| NYC | val | V1 | 32,156 | 0.6727 | 0.1473 | 0.3362 | 0.4315 | 0.2380 |
| NYC | val | **GRU** | 32,156 | 0.6727 | **0.1102** | **0.2373** | **0.2948** | **0.1747** |
| NYC | test | FREQ | 31,623 | 0.7030 | 0.1454 | 0.3597 | 0.4668 | 0.2478 |
| NYC | test | TF | 31,623 | 0.7030 | 0.1400 | 0.3563 | 0.4608 | 0.2431 |
| NYC | test | V1 | 31,623 | 0.7030 | 0.1550 | 0.3588 | 0.4560 | 0.2510 |
| NYC | test | **GRU** | 31,623 | 0.7030 | **0.1057** | **0.2244** | **0.2825** | **0.1670** |
| TKY | val | FREQ | 84,064 | 0.7498 | 0.1448 | 0.3649 | 0.4729 | 0.2497 |
| TKY | val | TF | 84,064 | 0.7498 | 0.1384 | 0.3610 | 0.4653 | 0.2442 |
| TKY | val | V1 | 84,064 | 0.7498 | 0.1491 | 0.3669 | 0.4662 | 0.2514 |
| TKY | val | **GRU** | 84,064 | 0.7498 | **0.1191** | **0.2869** | **0.3583** | **0.2004** |
| TKY | test | FREQ | 82,270 | 0.7636 | 0.1447 | 0.3637 | 0.4720 | 0.2493 |
| TKY | test | TF | 82,270 | 0.7636 | 0.1383 | 0.3604 | 0.4663 | 0.2443 |
| TKY | test | V1 | 82,270 | 0.7636 | 0.1494 | 0.3704 | 0.4719 | 0.2533 |
| TKY | test | **GRU** | 82,270 | 0.7636 | **0.1138** | **0.2678** | **0.3393** | **0.1903** |

两城合并 test（`outputs/metrics_pooled_test.csv`，n = 113,893）：

| method | candidate_recall | recall@1 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|
| FREQ | 0.7468 | 0.1449 | 0.3626 | 0.4706 | 0.2489 |
| TF | 0.7468 | 0.1388 | 0.3592 | 0.4648 | 0.2439 |
| LR | 0.7468 | 0.1427 | 0.3741 | 0.4780 | 0.2498 |
| V1 | 0.7468 | 0.1510 | 0.3672 | 0.4675 | 0.2526 |
| **GRU** | 0.7468 | **0.1115** | **0.2558** | **0.3235** | **0.1838** |

同实例配对（test，逐实例比较 `rank_V1` 与 `rank_GRU`；`rank=0` 表示真值未进入候选集，
两种方法的 `rank=0` 数量完全相同）：

| city | n | 两城都命中候选集 | GRU 更好 | V1 更好 | 打平 |
|---|---|---|---|---|---|
| NYC | 31,623 | 22,230 | 3,864 | 15,220 | 3,146 |
| TKY | 82,270 | 62,820 | 13,838 | 39,513 | 9,469 |

该表已落盘在 **`outputs/gru_paired_comparison.csv`**
（列 `city,split,n,both_hit,gru_better,v1_better,tie,gru_rank0,v1_rank0`，含 val 与 test 四个组合），
由 `python src/step7_gru.py paired` 一键重建。

**读法**：在这套冻结口径下，**纯序列模型没有超过 V1**（两城 val/test 一致）。
这是一个如实报告的负面结果，不是实现缺陷：见第 5 节的口径声明与第 9 节的结构性上限，
以及第 12 节的"整系统对比"声明。

---

## 11. 接口与流水线

* `rank_GRU` 同时存在于两个地方：
  * `outputs/v1_ranks_{CITY}_{val,test}.csv`（主表，新增一列，既有列的值与顺序不变，
    按 `inst` 对齐，合并前有断言）；
  * `outputs/v1_ranks_gru_{CITY}_{val,test}.csv`（独立排名文件，列格式与主表一致，
    `true_location` 保持 `venue_id` 字符串，`top10_gru` 为 GRU 自己的 top-10 地点串）。
    该路径命中 `.gitignore` 的 `outputs/v1_ranks_*.csv` 规则 → **不入库、不进 ZIP**。
* 流水线位置（`run_final.sh` / `run_final.ps1`）：

  ```
  step3_candidates (NYC, TKY)
      -> step7_gru.py fit  (NYC, TKY)      # 只依赖 candidates/{CITY}_train.npz + data/splits/
      -> step8_seq2.py fit (NYC, TKY)      # R2-A：在 val 上选 (lambda, scope)，不重训 GRU
      -> step8_seq2.py fit-transformer     # R2-B：自注意力编码器（训练一次，缓存权重）
      -> step4_methods.py fit / apply      # apply 会从零重写主表，必须在 GRU apply 之前
      -> step7_gru.py apply (NYC, TKY)      # 把 rank_GRU 合并回主表
      -> step8_seq2.py apply (NYC, TKY)    # 把 rank_SEQ2 合并回主表
      -> step8_seq2.py apply-transformer   # 把 rank_TRANSFORMER 合并回主表
      -> step5_metrics.py                   # 三张指标表
      -> step8_seq2.py breakdown           # 冷热地点诊断表（同时重写冻结的 R1 表）
      -> merge_final / pack_outputs / check_interface
  ```

  `fit` 与 `apply` 用**不同的日志文件**（`logs/s7_gru_fit_{CITY}.log` /
  `logs/s7_gru_apply_{CITY}.log` / `logs/s8_seq2_{fit,apply}_{CITY}.log` /
  `logs/s8_tr_{fit,apply}_{CITY}.log`）。
* 消融（`src/step7_gru.py ablate`）只在 `RUN_ABLATION=1` 分支里跑，不进默认流程。
* **方法注册表**：`src/method_registry.py` 是方法列表的单一真源
  （`BASE_METHODS` + `EXTRA_METHODS` → `METHODS`）。
  `src/step5_metrics.py` 与 `tools/check_interface.py` **共用同一个** `load_rank_frame()`：
  它把 `outputs/v1_ranks_<method>_{city}_{split}.csv` 按 `inst` 合并进主表，
  `inst` 不一致 / 行数不符 / 列缺失的文件**跳过并打印 `[warn]`**（不抛异常）。
  三个指标表按**方法级**可用性过滤：某方法只要在任意 (city, split) 上缺列，
  就**整方法**从三张表中剔除，并打印一条汇总
  `[warn] method GRU unavailable (missing: NYC/test) — excluded from all metric tables`。

---

## 12. 【强制披露】整系统对比声明

> **GRU vs V1 是整系统对比，不是受控消融。**
>
> V1 使用 11 维手工特征，其中 `tbin`（地点 × 时段先验）的**训练期特征**已知**非严格逐时刻因果**
> （见 `docs/LEAKAGE_CHECK.md` 第 7 项与 `PROJECT_SPEC.md` §4 风险 2；但 V1 在 val/test 上的指标本身是
> 干净的，因为训练窗口整体早于 val/test）；而 GRU 是**纯序列模型、不使用任何 V1 特征**
> （也因此不使用 `tbin`）。
>
> 因此两者的差值**不得**被解释为"序列建模 vs 特征工程"的归因结论。
> 特征级归因由 R3 的特征组消融承担（含"仅把 `tbin` 换成逐实例因果版"的变体）。
>
> 本轮 GRU 相对 V1 的**总体**劣势，有一部分来自第 9 节的"学习式地点嵌入 vs 冷门地点"
> 结构性劣势（NYC test 8.99% / TKY test 2.78% 的实例属于此类），
> 另一部分来自"纯序列模型不使用流行度/空间/品类先验"这一设计选择本身。
> 本文件**不对这两部分做进一步拆分**（拆分需要 R3 的受控特征组消融）。

---

## 13. 复现命令

```bash
# 单城训练（幂等：config hash 未变则跳过重训）
python src/step7_gru.py fit NYC
python src/step7_gru.py fit TKY
# 打分并写出 rank_GRU（必须在 step4 apply 之后）
python src/step7_gru.py apply NYC val,test
python src/step7_gru.py apply TKY val,test
# 指标表 + 冷热诊断
python src/step5_metrics.py
python src/step7_gru.py breakdown
# 落盘的诊断数字（第 9.2 / 第 10 节引用的来源文件）
python src/step7_gru.py paired           # -> outputs/gru_paired_comparison.csv
python src/step7_gru.py counterfactual   # -> outputs/gru_cold_counterfactual.csv
# 消融（仅 val，约 25 min）
python src/step7_gru.py ablate
# R2：第二条序列路线（选参 -> 打分 -> 分解 -> 配对 -> 消融）
python src/step8_seq2.py fit NYC              # -> logs/seq2_config_NYC.json（只在 val 上选 lambda/scope）
python src/step8_seq2.py fit TKY
python src/step8_seq2.py apply NYC val,test   # -> outputs/v1_ranks_seq2_NYC_{val,test}.csv + rank_SEQ2
python src/step8_seq2.py apply TKY val,test
python src/step8_seq2.py breakdown            # -> outputs/cold_venue_breakdown_with_fallback.csv
python src/step8_seq2.py paired               # -> outputs/seq2_paired_comparison.csv
python src/step8_seq2.py ablate               # -> outputs/seq2_ablation.csv（含 R2-B 自注意力变体）
# 一键全流程
bash run_final.sh          # 或 .\run_final.ps1
RUN_ABLATION=1 bash run_final.sh
```

---

## 14. 参考文献

* Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Networks, 9(8), 1735–1780.
* Cho, K., Van Merriënboer, B., Gulcehre, C., & Bengio, Y. (2014). *Learning Phrase Representations
  using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP.
* Vaswani, A., et al. (2017). *Attention Is All You Need*. NeurIPS.（R2 的第二路线参照）
* Yang, Q., et al. (2017). *Predicting Next POI with Deep Sequential Embeddings*. AAAI.（本任务的数据集与任务设定）
* Cormack, J., et al. (2009). *Reciprocal Rank Fusion outperforms Condorcet and individual
  Rank Learning Methods*。（V1 的 RRF 融合）

---

# 第二部分：第二条序列路线（成员 2 / R2）

> 本部分对应 `src/step8_seq2.py`，交付两个方法：
> **`SEQ2`**（R2-A：GRU + 冷门兜底融合）与 **`TRANSFORMER`**（R2-B：纯序列的自注意力编码器）。
> 所有数字都来自 `outputs/` 与 `logs/` 下由脚本实际运行产生的文件
> （R2 的运行日志：`logs/s8_seq2_*.log`、`logs/s8_tr_*.log`）。
> **`src/step7_gru.py` 未被修改**（它的内容哈希参与 R1 的 `config_hash`），R2 通过
> `from step7_gru import ...` **import 复用** R1 的数据装载 / 候选 / 打分 / 排名函数。

---

## 15. 第二条序列路线：GRU + 冷门兜底融合

### 15.1 出发点与设计选择

R1 留下两个结论，它们直接决定了 R2 的设计：

1. **纯序列模型弱于 V1**（val MRR：NYC 0.1747 vs 0.2380、TKY 0.2004 vs 0.2514），
   其中一部分差距来自"学习式地点嵌入"对冷门地点的**结构性劣势**（第 9 节）：
   训练窗零签到的地点在训练候选集中出现 **0 次**，embedding 行收不到任何梯度，
   其得分由随机初始值决定（`outputs/gru_cold_counterfactual.csv`）。
2. **序列信息本身是主要来源**（`no_history` 消融大幅下降）。

R2 要回答两个问题：**序列模型还有没有第二条可用路线？冷门地点这个结构性上限能不能补上一块？**

R2-A 的答案是"**推理期重排序**"——不重训序列模型，把 GRU 的打分与一个**手工兜底先验**融合：

```
score(c) = gru_score(c) + λ · fb(c) · scope(c)
```

选这条路的理由：(a) 不消耗训练预算；(b) 把"序列模型"与"手工先验"的贡献**分开度量**，
这是 R3 受控特征组消融的前置输入；(c) 兜底信号的因果性可以**逐项论证**，
而特征工程的 11 维向量做不到这一点。

### 15.2 兜底信号：只有三项，且全部严格因果

对实例 *i*（候选 `c ∈ cand_i`，用户历史最后一个地点 `v0`，其签到时刻 = `query_time`）：

| 信号 | 定义 | 因果性论证 |
|---|---|---|
| `pop(c)` | `CityData.cum_day[min(int((query_time - day0) // 86400), n_days)][c]` | `cum_day[d]` 只累计**严格早于第 d 天**的签到 → 严格因果（与 `step4_methods.py` 的取法完全相同） |
| `spatial(c)` | `exp(-haversine_km(loc(v0), loc(c)) / 1.5)`，`loc` 取 `CityData.lat/lon` | 与时点无关；`v0` 是**已发生**的签到 |
| `cat(c)` | `1 if CityData.cat[c] == CityData.cat[v0] else 0`（`cat < 0` 记 0） | 类别是地点静态属性，与时点无关 |

**兜底分**

```
z_pop(c) = (log1p(pop(c)) - mu_pop) / sd_pop        # mu_pop / sd_pop 只用 train split 的候选统计
fb(c)    = z_pop(c) + w_sp · spatial(c) + w_cat · cat(c)      # w_sp = w_cat = 1.0（手工设定，不调参）
```

`mu_pop` / `sd_pop` 是 **train split 的候选地点**上 `log1p(pop)` 的均值与标准差
（NYC：2.6646 / 1.4635；TKY：3.4565 / 2.1344），由 `train_pop_stats()` 一次遍历算出，
**只用训练数据**。

> **明确声明：本路线没有使用 `tbin`（地点 × 时段先验）。**
> 原因：V1 的 `tbin` 训练期特征已知**非严格逐时刻因果**（`docs/LEAKAGE_CHECK.md` 第 7 项、
> `PROJECT_SPEC.md` §4 风险 2），R3 正在修；把它带进新方法会让 R2 的数字与 R3 修完的
> V2 口径打架。实现层面：`src/step8_seq2.py` **从不调用 `CityData.features()`**
> （它返回含 `tbin` 的 11 维向量），只用 `lat / lon / cat / cum_day / day0 / n_days`；
> 单测 `tests/test_gru_r2.py::CausalityTests::test_the_fallback_code_never_uses_tbin_or_the_feature_vector`
> 对**去掉了 docstring 的源码**做断言（`"tbin"` / `"features("` 均不出现），
> 另有断言 `assertNotIn(".features(", module)` 保证整个模块都不构造 11 维特征向量。

### 15.3 融合公式、网格与选择准则

```
scope ∈ { "all", "cold_only" }
  "all"       ：对实例的每个候选都加 λ · fb(c)
  "cold_only" ：只对"训练窗零签到的候选"加 λ · fb(c)
λ 网格：{ 0, 0.25, 0.5, 1.0, 2.0, 4.0 }
```

* **选择准则**：在 **val** 上取 **val MRR 最大**；并列时取**更小的 λ**；同一 λ 内 scope 顺序
  `all` < `cold_only`。完整网格与选中值落盘在 `logs/seq2_config_{CITY}.json`。
* **test 只跑一次**：用选中的 `(λ, scope)` 对 test 打一次分、报一次，
  之后不再回头改 λ / scope（`src/step8_seq2.py` 的 `select_best()` 只接受 `split == "val"` 的行，
  传入 test 行直接 `raise ValueError`，单测覆盖）。
* 网格在**一次前向**里算完：GRU 打分与兜底分每批算一次，再对 12 个 `(λ, scope)` 组合分别融合
  （NYC val 3.6 s、TKY val 9.5 s）。
* **兜底只作用于打分，不改变训练**：GRU 权重仍是 R1 训练出来的
  （`outputs/cache/gru/{CITY}_model.pt`），本轮**没有重训 GRU**。

**val 网格全表**（`logs/seq2_config_{CITY}.json` 的 `grid` 字段；
右半部分是**冷门地点子集**上的同口径指标，见第 16 节）：

NYC val（`n = 32,156`，冷门子集 `n = 5,782`）：

| λ | scope | R@1 | R@5 | R@10 | MRR | 冷门 R@1 | 冷门 R@5 | 冷门 R@10 | 冷门 MRR |
|---|---|---|---|---|---|---|---|---|---|
| 0 | all | 0.1102 | 0.2373 | 0.2948 | 0.1747 | 0.0169 | 0.0467 | 0.0649 | 0.0353 |
| 0 | cold_only | 0.1102 | 0.2373 | 0.2948 | 0.1747 | 0.0169 | 0.0467 | 0.0649 | 0.0353 |
| 0.25 | all | 0.1129 | 0.2459 | 0.3028 | 0.1794 | 0.0166 | 0.0431 | 0.0604 | 0.0332 |
| 0.25 | cold_only | 0.1107 | 0.2386 | 0.2962 | 0.1755 | 0.0180 | 0.0476 | 0.0649 | 0.0363 |
| **0.5** | **all** | **0.1131** | **0.2484** | **0.3033** | **0.1802** | 0.0144 | 0.0375 | 0.0543 | 0.0294 |
| 0.5 | cold_only | 0.1110 | 0.2394 | 0.2968 | 0.1759 | 0.0189 | 0.0495 | 0.0642 | 0.0370 |
| 1.0 | all | 0.1060 | 0.2391 | 0.2926 | 0.1711 | 0.0097 | 0.0296 | 0.0415 | 0.0221 |
| 1.0 | cold_only | 0.1111 | 0.2405 | 0.2982 | 0.1764 | 0.0214 | 0.0496 | 0.0661 | 0.0393 |
| 2.0 | all | 0.0819 | 0.1982 | 0.2532 | 0.1397 | 0.0052 | 0.0190 | 0.0273 | 0.0138 |
| 2.0 | cold_only | 0.1108 | 0.2414 | 0.2989 | 0.1765 | 0.0282 | 0.0567 | 0.0695 | 0.0451 |
| 4.0 | all | 0.0553 | 0.1375 | 0.1873 | 0.0993 | 0.0016 | 0.0085 | 0.0126 | 0.0070 |
| 4.0 | cold_only | 0.1080 | 0.2418 | 0.3005 | 0.1744 | 0.0351 | 0.0718 | 0.0842 | 0.0534 |

TKY val（`n = 84,064`，冷门子集 `n = 7,312`）：

| λ | scope | R@1 | R@5 | R@10 | MRR | 冷门 R@1 | 冷门 R@5 | 冷门 R@10 | 冷门 MRR |
|---|---|---|---|---|---|---|---|---|---|
| 0 | all | 0.1191 | 0.2869 | 0.3583 | 0.2004 | 0.0041 | 0.0179 | 0.0300 | 0.0128 |
| 0 | cold_only | 0.1191 | 0.2869 | 0.3583 | 0.2004 | 0.0041 | 0.0179 | 0.0300 | 0.0128 |
| **0.25** | **all** | **0.1230** | **0.2963** | **0.3692** | **0.2066** | 0.0026 | 0.0130 | 0.0227 | 0.0097 |
| 0.25 | cold_only | 0.1197 | 0.2878 | 0.3593 | 0.2011 | 0.0040 | 0.0164 | 0.0283 | 0.0123 |
| 0.5 | all | 0.1204 | 0.2968 | 0.3712 | 0.2052 | 0.0018 | 0.0085 | 0.0168 | 0.0072 |
| 0.5 | cold_only | 0.1201 | 0.2887 | 0.3599 | 0.2016 | 0.0037 | 0.0165 | 0.0256 | 0.0117 |
| 1.0 | all | 0.1118 | 0.2810 | 0.3586 | 0.1939 | 0.0014 | 0.0037 | 0.0082 | 0.0046 |
| 1.0 | cold_only | 0.1206 | 0.2896 | 0.3609 | 0.2023 | 0.0038 | 0.0163 | 0.0227 | 0.0113 |
| 2.0 | all | 0.0945 | 0.2379 | 0.3216 | 0.1679 | 0.0004 | 0.0018 | 0.0031 | 0.0024 |
| 2.0 | cold_only | 0.1206 | 0.2900 | 0.3617 | 0.2026 | 0.0056 | 0.0150 | 0.0209 | 0.0119 |
| 4.0 | all | 0.0773 | 0.1887 | 0.2685 | 0.1375 | 0.0000 | 0.0005 | 0.0014 | 0.0013 |
| 4.0 | cold_only | 0.1187 | 0.2894 | 0.3621 | 0.2013 | 0.0086 | 0.0185 | 0.0238 | 0.0143 |

**选中**：NYC `λ = 0.5, scope = all`；TKY `λ = 0.25, scope = all`。
两城的 `λ = 0` 行与 R1 的 GRU base **逐位相同**（0.1102/0.2373/0.2948/0.1747 与
0.1191/0.2869/0.3583/0.2004），说明融合层没有改变打分口径。

### 15.4 冷门集合的口径

`scope = "cold_only"` 用的冷门集合 = **训练窗零签到的地点**，与 R1 冷热诊断
（`outputs/cold_venue_breakdown.csv`）**完全一致**：
`data/processed/processed_{CITY}.csv` 中 `split_window == "train"` 的 `venue_index` 集合的补集。
NYC 冷门地点 **7,171 / 38,333**，TKY **10,783 / 61,858**（与第 9.1 节一致）。

> 口径说明：任务书 §D 把这个集合写成"`split_window != "train"` 的 `venue_index`"。
> 这两个集合在 NYC 上分别是 7,171 与 18,715 个地点——后者包含"训练窗出现过、但在 val/test 窗
> 也出现过"的地点，而那些地点的 embedding 是**训练过的**，不属于"冷门（无梯度）"这一类。
> 本实现采用与 R1 冷热诊断一致的口径（7,171 / 10,783），并在
> `logs/seq2_config_{CITY}.json` 的 `fallback.n_cold_venues` 字段记录。

### 15.5 R2-B：第二条"纯序列"路线（自注意力变体）

* **结构**：`venue embedding (+ 可选时间间隔通道)` → `nn.TransformerEncoder`
  （`d_model=64, nhead=4, dim_feedforward=256, dropout=0.1, 1 层, batch_first=True`，
  padding mask）→ 在**最后一个有效位置**读出状态 → 与候选地点嵌入做点积打分。
  编码器是**双向**的，但读出位置之后的填充被 mask 掉，读出状态只能看到**历史**，
  与 GRU 的读出语义一致（"用整段历史、绝不用未来"）。
* **与 GRU 完全对齐的部分**：同一份输入（`hist_sequence` / `hist_times`，L=30）、
  同一个 listwise softmax 目标、同样的"真值不在候选集就剔除"处理、同一随机种子、
  同样的 4 epoch 全量训练（NYC 102,453 / TKY 289,711 个训练实例）。
* **相对"完整 Transformer"缩小了什么、为什么**：只做 **1 层、d=64**，
  **不加**位置编码以外的额外结构、不做预训练、不调层数/头数。
  原因是本轮的定位是"受控的第二条纯序列路线"（换编码器、不换数据与目标），
  而不是在 CPU 上训练一个大模型（`torch 2.14.1+cpu`，无 GPU）。
* **一个必要的工程细节**：Transformer 读出是 LayerNorm 归一化过的，
  与候选嵌入点积后 logit 的量级比 GRU（tanh 状态）大约 `sqrt(d)` 倍，
  初始 loss 因此高达 **15.02**（GRU 为 5.73），训练动态被 logit 量级支配。
  为使对比落在"编码器"而不是"logit 量级"上，加了一个**可学习标量**
  `logit_scale`（初值 `1/sqrt(d)`）：加上之后初始 loss 变为 **5.25**（与 GRU 同量级）。
  不加标量的那一版 NYC val MRR 为 0.1642（明显更差），属于量级失真，**不作为结论**。
* **判定准则**（任务书 §E）：val MRR 不优于 GRU base 就不作为正式方法。
  **实测：两城都优于 GRU base**（NYC val MRR **0.1897** vs GRU 0.1747、
  TKY val MRR **0.2187** vs GRU 0.2004），因此按该准则**登记为正式方法 `TRANSFORMER`**
  （`src/method_registry.py` 的 `EXTRA_METHODS`），独立排名文件
  `outputs/v1_ranks_transformer_{CITY}_{val,test}.csv`，主表列 `rank_TRANSFORMER`，
  三张指标表都有它的行。权重落在 `outputs/cache/seq2/{CITY}_transformer.pt`
  （`.gitignore` 已忽略该目录），训练历史落在 `logs/seq2_transformer_history_{CITY}.json`
  （含 loss 曲线与 `wall_sec_fit`）。

### 15.6 消融表

完整表在 **`outputs/seq2_ablation.csv`**（全部为 **val** 上的全实例口径；
`wall_sec` 对融合类变体是"一次 val 前向 + 全网格"的实测耗时，对 `gru_base` 是 R1 的**训练**耗时，
对 `transformer` 是**训练**耗时；`n_train_used` 是冻结 GRU 的训练实例数，融合本身不重训）。
R1 的消融基线在 `outputs/gru_ablation.csv`（只读，未被改动）。

| city | variant | route | λ | scope | wall_sec | val R@1 | val R@5 | val R@10 | val MRR | 冷门 MRR |
|---|---|---|---|---|---|---|---|---|---|---|
| NYC | `gru_base` | gru | 0 | none | 64.4 | 0.1102 | 0.2373 | 0.2948 | 0.1747 | 0.0353 |
| NYC | `fusion_lam0` | fusion | 0 | all | 3.6 | 0.1102 | 0.2373 | 0.2948 | 0.1747 | 0.0353 |
| NYC | `fusion_scope_all` | fusion | 0.5 | all | 3.6 | 0.1131 | 0.2484 | 0.3033 | 0.1802 | 0.0294 |
| NYC | `fusion_scope_cold_only` | fusion | 2.0 | cold_only | 3.6 | 0.1108 | 0.2414 | 0.2989 | 0.1765 | 0.0451 |
| NYC | `fusion_selected` | fusion | 0.5 | all | 3.6 | 0.1131 | 0.2484 | 0.3033 | 0.1802 | 0.0294 |
| TKY | `gru_base` | gru | 0 | none | 174.2 | 0.1191 | 0.2869 | 0.3583 | 0.2004 | 0.0128 |
| TKY | `fusion_lam0` | fusion | 0 | all | 9.5 | 0.1191 | 0.2869 | 0.3583 | 0.2004 | 0.0128 |
| TKY | `fusion_scope_all` | fusion | 0.25 | all | 9.5 | 0.1230 | 0.2963 | 0.3692 | 0.2066 | 0.0097 |
| TKY | `fusion_scope_cold_only` | fusion | 2.0 | cold_only | 9.5 | 0.1206 | 0.2900 | 0.3617 | 0.2026 | 0.0119 |
| TKY | `fusion_selected` | fusion | 0.25 | all | 9.5 | 0.1230 | 0.2963 | 0.3692 | 0.2066 | 0.0097 |
| NYC | `transformer` | transformer | 0 | none | 171.5 | **0.1245** | 0.2550 | 0.3093 | **0.1897** | 0.0378 |
| TKY | `transformer` | transformer | 0 | none | 519.9 | **0.1398** | 0.3033 | 0.3685 | **0.2187** | 0.0120 |

（表中省略了 `fallback_cold_prior_lam*` 四行探索性变体，见第 16.3 节；
完整内容以 `outputs/seq2_ablation.csv` 为准。`transformer` 行的 `wall_sec` 是**训练**耗时，
`n_train_used` 与 GRU 相同（NYC 102,453 / TKY 289,711），也是全量训练、无降采样。）

---

## 16. 冷门地点兜底：能得到什么、不能得到什么

### 16.1 兜底前后的冷热分解（test）

表 **`outputs/cold_venue_breakdown_with_fallback.csv`**（列 `city, split, bucket_kind,
venue_group, n, n_candidate_hit, method, n_scored, recall@1, recall@5, recall@10, mrr`；
`split` 覆盖 val/test，`bucket_kind = venue_freshness`，`method` 覆盖 POP…V1、GRU、SEQ2、TRANSFORMER；
共 72 行 = 2 城 × 2 split × 2 桶 × 9 方法）。
口径与第 9.1 节完全一致：分母是桶内**全部实例**，真值不在候选集记 `rank = 0` 计为失败。

**test 的关键行**（val 行见该文件）：

| city | venue_group | n | n_candidate_hit | method | recall@1 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| NYC | venue_cold | 6,470 | 2,844 | **GRU** | 0.0325 | 0.0808 | 0.1096 | 0.0609 |
| NYC | venue_cold | 6,470 | 2,844 | **SEQ2** | **0.0312** | **0.0711** | **0.0951** | **0.0551** |
| NYC | venue_cold | 6,470 | 2,844 | TRANSFORMER | 0.0289 | 0.0811 | 0.1119 | 0.0586 |
| NYC | venue_cold | 6,470 | 2,844 | V1 | 0.0192 | 0.1246 | 0.1921 | 0.0733 |
| NYC | venue_warm | 25,153 | 19,386 | **GRU** | 0.1245 | 0.2613 | 0.3270 | 0.1942 |
| NYC | venue_warm | 25,153 | 19,386 | **SEQ2** | **0.1351** | **0.2806** | **0.3467** | **0.2081** |
| NYC | venue_warm | 25,153 | 19,386 | **TRANSFORMER** | **0.1442** | **0.2847** | **0.3452** | **0.2146** |
| NYC | venue_warm | 25,153 | 19,386 | V1 | 0.1899 | 0.4191 | 0.5238 | 0.2967 |
| TKY | venue_cold | 7,683 | 2,290 | **GRU** | 0.0113 | 0.0357 | 0.0561 | 0.0273 |
| TKY | venue_cold | 7,683 | 2,290 | **SEQ2** | **0.0091** | **0.0268** | **0.0441** | **0.0225** |
| TKY | venue_cold | 7,683 | 2,290 | TRANSFORMER | 0.0125 | 0.0363 | 0.0584 | 0.0282 |
| TKY | venue_cold | 7,683 | 2,290 | V1 | 0.0060 | 0.0329 | 0.0742 | 0.0275 |
| TKY | venue_warm | 74,587 | 60,530 | **GRU** | 0.1243 | 0.2918 | 0.3685 | 0.2071 |
| TKY | venue_warm | 74,587 | 60,530 | **SEQ2** | **0.1296** | **0.3091** | **0.3861** | **0.2170** |
| TKY | venue_warm | 74,587 | 60,530 | **TRANSFORMER** | **0.1473** | **0.3149** | **0.3828** | **0.2296** |
| TKY | venue_warm | 74,587 | 60,530 | V1 | 0.1642 | 0.4052 | 0.5129 | 0.2765 |

**读法（先说不好听的那部分）**：交付的 `SEQ2`（`scope = all`）在**冷门桶上是变差的**
（NYC 冷门 MRR 0.0609 → 0.0551，TKY 0.0273 → 0.0225），
增益**全部来自暖桶**（NYC 暖桶 MRR 0.1942 → 0.2081，TKY 0.2071 → 0.2170）。
第 16.2 节给出原因，第 16.3 节给出"冷门兜底到底能不能做"的进一步证据。

### 16.2 诊断：为什么冻结口径下的兜底在冷门桶上反而变差

`z_pop(c) = (log1p(pop(c)) - mu_pop) / sd_pop` 是**全局**标准化的流行度，
而冷门地点的定义就是"训练窗零签到"——它们的 `pop` 天然**低于**训练候选集的平均水平，
于是 `z_pop` 对它们**系统性地为负**。实测（test 的候选集）：

| city | 冷门候选占候选槽位 | 冷门候选 `z_pop` 均值 | 冷门候选 `z_pop ≤ 0` 比例 | 暖候选 `z_pop` 均值 |
|---|---|---|---|---|
| NYC | 8.23% | **−1.158** | **96.4%** | +0.368 |
| TKY | 6.55% | **−1.226** | **99.8%** | +0.277 |

于是：在 `scope = all` 下，`λ · fb(c)` 对绝大多数冷门候选是**负的**——
融合层实际上是在**给冷门地点降权**，与"兜底"的意图相反。
这解释了 16.1 节里"冷门桶变差、暖桶变好"的分裂现象：
融合层实际上在做一个**流行度先验**，而流行度先验对冷门地点本来就是负面的。

**这不是实现 bug，而是冻结口径的必然结果**：任务书 §D 明确规定 `z_pop` 用 train 候选统计
做标准化，`w_sp = w_cat = 1.0`，且 `scope` 只有 `all` / `cold_only` 两个取值。
本轮**按冻结口径实现**，并把上述诊断如实写出来。

### 16.3 探索性变体（**未交付**）：把兜底先验改成非负

在**只用于消融表**的探索分支里，把流行度项从"标准化后的 `z_pop`"换成**未标准化的
`log1p(pop)`**（恒 ≥ 0），其余不变（同样只用 pop / spatial / cat，仍然不用 `tbin`）。
这样兜底分对冷门候选**不再为负**，可以真正把它们"抬起来"。val 上的权衡曲线
（`outputs/seq2_ablation.csv` 的 `fallback_cold_prior_lam*` 行）：

| city | variant | λ | val R@1 | val MRR | 冷门 MRR | 相对 GRU base 的整体 MRR | 相对 GRU base 的冷门 MRR |
|---|---|---|---|---|---|---|---|
| NYC | `gru_base` | – | 0.1102 | 0.1747 | 0.0353 | – | – |
| NYC | `fallback_cold_prior_lam0.5` | 0.5 | 0.1072 | 0.1730 | 0.0625 | −0.0017 | **+77%** |
| NYC | `fallback_cold_prior_lam1` | 1.0 | 0.0993 | 0.1656 | 0.0872 | −0.0091 | +147% |
| NYC | `fallback_cold_prior_lam2` | 2.0 | 0.0725 | 0.1401 | 0.1156 | −0.0346 | +227% |
| NYC | `fallback_cold_prior_lam4` | 4.0 | 0.0418 | 0.1032 | 0.1305 | −0.0715 | +270% |
| TKY | `gru_base` | – | 0.1191 | 0.2004 | 0.0128 | – | – |
| TKY | `fallback_cold_prior_lam0.5` | 0.5 | 0.1145 | 0.1951 | 0.0244 | −0.0053 | **+91%** |
| TKY | `fallback_cold_prior_lam1` | 1.0 | 0.1039 | 0.1840 | 0.0368 | −0.0164 | +188% |
| TKY | `fallback_cold_prior_lam2` | 2.0 | 0.0716 | 0.1486 | 0.0519 | −0.0518 | +305% |
| TKY | `fallback_cold_prior_lam4` | 4.0 | 0.0278 | 0.0951 | 0.0615 | −0.1053 | +380% |

**结论（同时说明为什么没有交付）**：

* **冷门兜底是有效的**：非负先验能把冷门桶的 MRR 抬高 1.8~4.8 倍
  （λ = 0.5：NYC 0.0353 → 0.0625（+77%）、TKY 0.0128 → 0.0244（+91%）；
  λ = 4：NYC 0.1305（3.7 倍）、TKY 0.0615（4.8 倍））。
  也就是说，第 9.2 节的"冷门地点结构性上限"**不是不可突破的**，
  突破的办法是**不再用模型那一份未训练的嵌入给冷门地点打分**，而是给一个先验。
* **代价在整体口径上**：λ = 0.5 时整体 MRR 只掉 0.0017（NYC）/ 0.0053（TKY），
  λ ≥ 1 时整体指标快速恶化（冷门候选被整体抬到前面，把真正的暖门真值挤下去）。
* **本轮不交付它的原因**：(a) 计划冻结了 R2-A 的公式与 `scope` 取值，
  改公式属于改口径，需要 R3/R4 决策；(b) 交付方法的选择准则（val 整体 MRR 最大）
  在这个数据上**必然选不到它**——冷门实例只占 val 的 18%（NYC）/ 8.7%（TKY），
  冷门候选槽位只占候选槽位的 8.2%（NYC test）/ 6.6%（TKY test），整体 MRR 对冷门桶不敏感；
  (c) 探索性变体只在 **val** 上跑过，**没有**在 test 上报数（避免用 test 调参）。

> **给 R3 / R4 的建议**：如果目标是"冷启动"，选择准则不能只看整体 MRR。
> 一个可执行的方案是：把 `scope = cold_only` 与**非负**流行度先验固定下来，
> 再用 λ 网格在 **冷门桶指标**（或"整体 MRR + 冷门 MRR"的显式组合）上选。
> 本轮已把两套网格（标准化 / 非负）都落盘在 `outputs/seq2_ablation.csv` 与
> `logs/seq2_config_{CITY}.json` 里，R3/R4 可以直接取用。

### 16.4 与 V1 的关系（口径声明）

`SEQ2` = **GRU 的打分** + **一个手工先验**。它**不是**"纯序列模型"，
和 V1 一样**使用了手工特征**（pop / spatial / cat），因此：

* `SEQ2` vs `GRU` 的比较是**受控的**（只差一个推理期先验，权重相同），
  这正是 R2 想回答的问题；
* `TRANSFORMER` vs `GRU` 的比较**同样是受控的**（同一份输入、同一个训练目标，
  只换编码器；两者都**不使用任何手工特征**，也都不用 `tbin`）；
* `SEQ2` / `TRANSFORMER` vs `V1` 的比较**仍然不是受控消融**
  （第 12 节的强制披露继续适用）：V1 有 11 维特征（含 `tbin`），SEQ2 有 3 维（不含 `tbin`），
  TRANSFORMER 有 0 维，三者的"手工特征量"不同，差值**不能**被解释为
  "序列 vs 特征工程"的归因结论。

---

## 17. R2 结论

### 17.1 R2-A（融合路线 `SEQ2`）：增益**有，但很小**

* **val（选参口径）**：NYC val MRR 0.1747 → **0.1802**（+3.1%）、R@1 0.1102 → 0.1131；
  TKY val MRR 0.2004 → **0.2066**（+3.1%）、R@1 0.1191 → 0.1230。
* **test（只报一次）**：NYC 0.1670 → **0.1768**（+5.9%）、TKY 0.1903 → **0.1988**（+4.5%）；
  两城合并 test（`outputs/metrics_pooled_test.csv`，n = 113,893）R@1 0.1115 → **0.1171**、
  MRR 0.1838 → **0.1927**。
* **同实例配对**（`outputs/seq2_paired_comparison.csv`，`rank = 0` 不计入胜负）：

  | city | split | 两者都命中候选集 | SEQ2 更好 | V1 更好 | 打平 | SEQ2 更好（vs GRU） | GRU 更好（vs GRU） | 打平（vs GRU） |
  |---|---|---|---|---|---|---|---|---|
  | NYC | val | 21,631 | 4,098 | 13,744 | 3,789 | 7,270 | 8,862 | 5,499 |
  | NYC | test | 22,230 | 3,867 | 14,834 | 3,529 | 8,582 | 8,644 | 5,004 |
  | TKY | val | 63,028 | 15,477 | 36,786 | 10,765 | 24,665 | 18,882 | 19,481 |
  | TKY | test | 62,820 | 14,688 | 38,215 | 9,917 | 26,776 | 18,400 | 17,644 |

  **必须点出的细节**：在 **NYC test** 上，SEQ2 与 GRU 的逐实例胜负是
  **8,582 : 8,644**（几乎持平），尽管聚合指标提升了 0.0098 MRR；
  在 **TKY test** 上才是明显的 26,776 : 18,400。
  也就是说 **NYC 上的"增益"很可能是边际的、未必显著**——
  这正是 R4 显著性检验（符号检验 / 配对 bootstrap）需要回答的问题，
  本轮**不做**显著性结论。

### 17.2 R2-B（自注意力路线 `TRANSFORMER`）：**有增益，且是本轮最大的序列侧增益**

同输入、同目标、只换编码器的 1 层自注意力编码器在 **val 上两城都优于 GRU base**
（NYC 0.1897 vs 0.1747、TKY 0.2187 vs 0.2004），按任务书 §E 的准则登记为正式方法
`TRANSFORMER`。**test（只报一次）**：

| city | split | method | n | candidate_recall | recall@1 | recall@5 | recall@10 | mrr |
|---|---|---|---|---|---|---|---|---|
| NYC | val | GRU | 32,156 | 0.6727 | 0.1102 | 0.2373 | 0.2948 | 0.1747 |
| NYC | val | SEQ2 | 32,156 | 0.6727 | 0.1131 | 0.2484 | 0.3033 | 0.1802 |
| NYC | val | **TRANSFORMER** | 32,156 | 0.6727 | **0.1245** | 0.2550 | 0.3093 | **0.1897** |
| NYC | val | V1 | 32,156 | 0.6727 | 0.1473 | 0.3362 | 0.4315 | 0.2380 |
| NYC | test | GRU | 31,623 | 0.7030 | 0.1057 | 0.2244 | 0.2825 | 0.1670 |
| NYC | test | SEQ2 | 31,623 | 0.7030 | 0.1139 | 0.2377 | 0.2952 | 0.1768 |
| NYC | test | **TRANSFORMER** | 31,623 | 0.7030 | **0.1206** | 0.2431 | 0.2975 | **0.1827** |
| NYC | test | V1 | 31,623 | 0.7030 | 0.1550 | 0.3588 | 0.4560 | 0.2510 |
| TKY | val | GRU | 84,064 | 0.7498 | 0.1191 | 0.2869 | 0.3583 | 0.2004 |
| TKY | val | SEQ2 | 84,064 | 0.7498 | 0.1230 | 0.2963 | 0.3692 | 0.2066 |
| TKY | val | **TRANSFORMER** | 84,064 | 0.7498 | **0.1398** | 0.3033 | 0.3685 | **0.2187** |
| TKY | val | V1 | 84,064 | 0.7498 | 0.1491 | 0.3669 | 0.4662 | 0.2514 |
| TKY | test | GRU | 82,270 | 0.7636 | 0.1138 | 0.2678 | 0.3393 | 0.1903 |
| TKY | test | SEQ2 | 82,270 | 0.7636 | 0.1183 | 0.2827 | 0.3542 | 0.1988 |
| TKY | test | **TRANSFORMER** | 82,270 | 0.7636 | **0.1347** | 0.2889 | 0.3525 | **0.2108** |
| TKY | test | V1 | 82,270 | 0.7636 | 0.1494 | 0.3704 | 0.4719 | 0.2533 |

两城合并 test：GRU R@1 0.1115 / MRR 0.1838 → SEQ2 **0.1171 / 0.1927** →
TRANSFORMER **0.1308 / 0.2030**（V1 为 0.1510 / 0.2526）。
逐实例配对（test）：NYC `TRANSFORMER` 比 V1 好的实例 4,177 个、V1 更好的 14,608 个、
打平 3,445 个；TKY 分别是 15,456 / 37,025 / 10,339。

**这回答了 R2 的第一个问题**：**序列模型还有第二条可用路线**——
把循环换成自注意力，在同一份输入、同一训练目标下，val MRR 提升 **+8.6%（NYC）/
+9.1%（TKY）**，比融合路线的 +3.1% 更大。
但**它仍然弱于 V1**（合并 test MRR 0.2030 vs 0.2526）。

### 17.3 无增益 / 负增益的部分（如实记录）

* **两条序列路线都仍然弱于 V1**：合并 test MRR 最好的 TRANSFORMER 0.2030 vs V1 **0.2526**
  （差距 0.0496），R@1 0.1308 vs **0.1510**。
  加入手工先验、换成自注意力，**都没有**改变"序列路线追不上 V1"这一结论。
* **交付的 SEQ2 在冷门桶上比 GRU 更差**（第 16.1 / 16.2 节）：冻结口径下的标准化流行度
  对冷门地点是**负分**，等于系统性降权。
* **冷门地点的结构性上限没有被交付方法突破**（第 16.3 节给出突破办法，但本轮未交付）。
* **R2-A 的融合只在 GRU 上做**：冻结公式写的是 `gru_score + λ·fb`，
  本轮**没有**把它套到自注意力编码器上（那会是第三条路线，属于计划外扩张）。
  R3 可以直接用 `evaluate_split()`（与模型无关的接口）复现这条路线。

### 17.4 交付清单与遗留问题

**交付**：方法名 `SEQ2`（GRU + 兜底融合）与 `TRANSFORMER`（R2-B 自注意力路线），
两者都已注册进 `src/method_registry.py` 的 `EXTRA_METHODS`；
`outputs/v1_ranks_seq2_{CITY}_{val,test}.csv` 与
`outputs/v1_ranks_transformer_{CITY}_{val,test}.csv`、主表新增的 `rank_SEQ2` /
`rank_TRANSFORMER` 列、三张指标表中的 `SEQ2` / `TRANSFORMER` 行、
`outputs/cold_venue_breakdown_with_fallback.csv`、`outputs/seq2_ablation.csv`、
`outputs/seq2_paired_comparison.csv`、`logs/seq2_config_{CITY}.json`、
`logs/seq2_history_{CITY}.json`、`logs/seq2_transformer_history_{CITY}.json`、
`tests/test_gru_r2.py`（32 个单测）。

**遗留问题（交给 R3 / R4）**：

1. **冷启动的选择准则**：整体 MRR 对冷门桶不敏感（冷门实例占 val 18%/8.7%），
   是否应该用"整体 + 冷门"的显式组合准则？（第 16.3 节）
2. **兜底公式的符号**：标准化流行度对冷门地点是负分，非负先验能把冷门 MRR 抬高 1.8~4.8 倍，
   是否采用？（第 16.3 节）
3. **显著性检验**：NYC test 上 SEQ2 vs GRU 的配对胜负几乎持平（8,582 : 8,644），
   聚合指标的 +0.0098 MRR 是否显著？（R4）
4. **自注意力路线的后续**：层数 / 维度 / 是否加时间间隔通道都没调过；
   把兜底融合套到自注意力编码器上（第三条路线）也可能继续提升。
   `outputs/cache/seq2/{CITY}_transformer.pt` 与 `evaluate_split()` 已经在库里。
5. **与 V1 的受控对比**：SEQ2 / TRANSFORMER 已经把"序列 + 3 维手工先验"与
   V1 的"11 维手工特征 + LR"分开，R3 的特征组消融可以以此为基线。
6. **第 12 节的强制披露继续适用**：SEQ2 / TRANSFORMER vs V1 不是受控消融，
   差值不得作归因结论。

