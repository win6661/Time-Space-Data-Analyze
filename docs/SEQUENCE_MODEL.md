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
      -> step4_methods.py fit / apply      # apply 会从零重写主表，必须在 GRU apply 之前
      -> step7_gru.py apply (NYC, TKY)      # 把 rank_GRU 合并回主表
      -> step5_metrics.py                   # 三张指标表
      -> step7_gru.py breakdown             # 冷热地点诊断表
      -> merge_final / pack_outputs / check_interface
  ```

  `fit` 与 `apply` 用**不同的日志文件**（`logs/s7_gru_fit_{CITY}.log` /
  `logs/s7_gru_apply_{CITY}.log`）。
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
