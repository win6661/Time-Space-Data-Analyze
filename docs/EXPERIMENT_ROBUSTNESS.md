# 附加实验：类别加权、FGM 对抗训练与候选 embedding

> 本文件记录从 base HYBRID 出发的探索实验。**最终 `RRF(base, FGM)` 已并入
> 主结果**（报告 §3.6、`outputs/strong_hybrid_grid.csv`）；类别加权、TKY
> 全量训练、候选 embedding 等仍未并入主结果。实验脚本、逐次结果与 checkpoint
> 保留在 git 仓库，但通过 `.gitattributes export-ignore` 不进入最终提交 ZIP。
>
> 最终版 HYBRID 的训练代码在 `src/step9_strong.py`；本文件中的 FGM 单分支
> 与 RRF 融合数字是受控消融，类别加权/候选 embedding 是未采用的尝试。

## 1. 实验设置

- 模型：最终 HYBRID（GRU 用户向量 + 10 维严格因果候选特征 → MLP）。
- 数据/协议：与主实验完全一致；NYC 用全部训练实例，TKY 用发布配置的
  100,000 个训练实例；随机种子 20261217，4 epoch，batch size 与学习率同主配置。
- 候选集、特征缓存、候选召回均未改变；因此差异只来自训练目标/正则。

### 1.1 类别加权

- 类别：地点（venue）类别，即候选排序中的真实地点。
- 权重：用**完整训练集**中目标地点出现频率 `freq(v)` 的 `freq(v)^(-alpha)`
  作为该实例的损失权重，按采样后训练集均值归一化为 1。
- 测试 `alpha = 0.25 / 0.5`；alpha 越大，越偏向冷门地点。

### 1.2 FGM 对抗训练

- Fast Gradient Method：对 GRU 历史 token 的 venue embedding 输出按
  `eps * grad / ||grad||` 做扰动，再计算对抗损失；干净损失与对抗损失梯度
  共同更新参数。embedding 权重本身不被修改，padding 位置不做扰动。
- 测试 `eps = 0.2 / 0.5`。baseline 为 `eps=0`。

### 1.3 候选 venue embedding

- 在 HYBRID 的 MLP 输入中额外拼接候选地点的 venue embedding
  （与 GRU 历史编码共享同一张 venue embedding 表）。
- 这是对“排序端缺候选身份表示”的直接对照；不改变候选集与特征。
- 只评估 val，未在 test 上继续评估。

## 2. Val 结果（全部用全实例分母）

| 配置 | val MRR | val R@1 | val R@5 | val R@10 | venue_cold MRR |
|---|---:|---:|---:|---:|---:|
| base HYBRID | 0.285400 | 0.185287 | 0.400138 | 0.487661 | 0.034740 |
| cw025 | 0.273861 | 0.176682 | 0.383196 | 0.472759 | 0.043940 |
| cw05 | 0.243039 | 0.154130 | 0.337971 | 0.425391 | 0.053742 |
| fgm02 | **0.287045** | 0.187257 | **0.402624** | **0.489141** | 0.035801 |
| fgm05 | **0.287045** | **0.187515** | 0.401859 | 0.488642 | 0.035953 |
| cw05 + fgm02 | 0.243507 | 0.154285 | 0.339348 | 0.426415 | 0.055118 |
| candemb | 0.284136 | 0.186044 | 0.397668 | 0.483764 | 0.038085 |

base 的 val 结果与主仓库已发布 HYBRID 完全一致，说明实验训练循环是受控的。

## 3. 选定 FGM02 的 test 结果

按 val 选择 `fgm02`（与 fgm05 的 MRR 相同，但 R@5/R@10 更好、扰动更小）。
test 只评估这一次：

| 城市 | base MRR | FGM02 MRR | ΔMRR | p(Wilcoxon) |
|---|---:|---:|---:|---:|
| NYC | 0.276605 | 0.278429 | +0.001824 | 0.0538 |
| TKY | 0.295036 | 0.296519 | +0.001483 | 1.64e-15 |
| ALL | 0.289919 | **0.291496** | **+0.001578（+0.54%）** | 3.09e-14 |

test 的 R@1/R@5/R@10 也同步小幅提升（合并 0.187158→0.188747 /
0.409534→0.410640 / 0.499925→0.501146）。

## 4. 结论与建议

1. **FGM 有效但幅度小**：合并 val MRR +0.58%、test MRR +0.54%，方向在两城
   和 R@1/R@5/R@10 上一致；合并 test 的 Wilcoxon p=3.09e-14，NYC 单城 p=0.054
   不显著。训练时间约 1.7 倍。属于可用的鲁棒性正则，但不足以大幅改变主结论。
2. **类别加权是明显的 trade-off**：venue_cold MRR 显著提高（cw05 下 NYC
   0.0572→0.0785、TKY 0.0170→0.0342），但全实例 MRR 显著下降（cw05 合并
   0.2854→0.2430）。原因是全实例指标主要由热门/重复地点主导，给冷门类别
   加权会牺牲这些实例。它适合做“冷启动专用”辅助模型，不适合替换主 HYBRID。
3. 若只加入一个改动，建议 **FGM eps=0.2**；类别加权不建议进入主方法。
   是否替换最终 HYBRID 需另行决定，因为会牵动 12 方法主表、显著性检验、
   报告/PPT 与提交包。
   候选 venue embedding 的对照结果也偏负：整体 val MRR 0.285400→0.284136，
   但 R@1 0.185287→0.186044、venue_cold MRR 0.034740→0.038085；暂不采用。
4. 当前结果来自单随机种子和单次 val 选择；若要写入正式结论，建议补
   2–3 个 seed 验证稳定性后再定。

## 5. 复现入口

```bash
python src/exp_hybrid_robustness.py --city NYC --names base,cw05,fgm02,cw05_fgm02
python src/exp_hybrid_robustness.py --city TKY --names base,cw05,fgm02,cw05_fgm02
python src/exp_hybrid_robustness.py --city NYC --names candemb
python src/exp_hybrid_robustness.py --city TKY --names candemb
python src/exp_hybrid_robustness.py --city TKY --names full --max-train 1000000
```

结果：`outputs/exp_hybrid_robustness_{CITY}.csv`、
`outputs/exp_hybrid_robustness_summary.csv`、
`outputs/exp_hybrid_test_fgm02_summary.csv`；
checkpoint 在 `outputs/cache/exp/`，日志在 `logs/exp_hybrid_*`。

## 6. 追加：TKY 全量训练与 base+FGM RRF 集成

### 6.1 TKY 全量训练

TKY 当前发布配置只采样 100,000 个训练实例；用全部 289,711 个实例
（`max_train=1000000`，实际不采样）训练同一 HYBRID：

| 配置 | val MRR | val R@1 | val R@5 | val R@10 | 训练时间 |
|---|---:|---:|---:|---:|---:|
| base 100k | 0.293978 | 0.191354 | 0.412329 | 0.500381 | 553.5 s |
| full 289,711 | **0.298804** | **0.197778** | **0.415291** | **0.504045** | 1238.2 s |

全量训练把 TKY val MRR 提高约 1.64%、R@1 提高约 3.36%，代价是约 2.2 倍训练时间。

### 6.2 base HYBRID + FGM HYBRID 的 RRF 集成

将 base HYBRID 与 FGM ε=0.2 版本各出一份候选排序，用 RRF（k=10、等权）
融合。这个融合在 val 上选择，随后在 test 上只评估一次：

| 指标 | base HYBRID | base+FGM RRF | 变化 |
|---|---:|---:|---:|
| 合并 val MRR | 0.285400 | **0.293606** | +2.87% 相对 |
| 合并 val R@1 | 0.185287 | **0.196765** | +6.20% 相对 |
| 合并 test MRR | 0.289919 | **0.298306** | +2.89% 相对 |
| 合并 test R@1 | 0.187158 | **0.198388** | +6.00% 相对 |
| 合并 test R@5 | 0.409534 | 0.413467 | +0.39 pt |
| 合并 test R@10 | 0.499925 | 0.502033 | +0.21 pt |

分城市 test：NYC MRR 0.276605→0.285533、TKY 0.295036→0.303216。
配对 Wilcoxon 的合并 p 值极小（<1e-300）。这是目前所有附加实验中
对 R@1 提升最大的一条；它需要同时保存两个 HYBRID 模型，是否并入
最终 12 方法/提交包需另行决定。当前主提交包仍使用 base HYBRID。
