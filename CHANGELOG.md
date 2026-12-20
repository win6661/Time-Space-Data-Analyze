# CHANGELOG

记录每个版本"改了什么、为什么改、影响了哪些文件与数字"。由**交付方**维护；接收方只读。

## v1.5 追加 — 2026-12-20 · 最终 HYBRID 升级为 RRF(base, FGM)

- `src/step9_strong.py` 的 HYBRID 训练改为两个同结构分支：`base` 与
  `FGM ε=0.2`；分别保存 `hybrid_<CITY>.pt` / `hybrid_fgm_<CITY>.pt`，
  在候选级做 RRF（k=10、等权）。`export-hybrid` 同样导出融合后的 Top-10。
- 最终合并 test：R@1 **0.1984**、R@5 **0.4135**、R@10 **0.5020**、
  MRR **0.2983**；相对 V1 的 MRR +18.1%。主表、显著性、分桶图、报告、
  PPT 与讲稿同步更新；用户活跃度三桶和 venue 冷热桶相对 V1 均显著。
- TKY 仍使用发布配置的 100k 训练实例；FGM 分支与 base 分支使用同一预算。
- 类别加权、候选 embedding、TKY 全量训练的探索性代码与结果仍只保留在
  git 仓库，不进入最终 ZIP。
- 最终 RRF 版本在 commit ae53117 的干净克隆完整重跑：`run_final.ps1` 退出码 0、
  接口 PASS、138 个单测 OK，耗时约 159.2 分钟；12 方法指标表、分桶表、
  HYBRID 网格与显著性 1,640 行均与主工作区逐值一致。

## v1.5 追加 — 2026-12-20 · 可选 FGM 与附加实验

- `src/step9_strong.py` 的 HYBRID 训练增加可选 FGM 对抗训练（GRU 历史 token
  embedding 扰动，`--fgm-eps`）；`HYBRID_CFG["fgm_eps"]` 默认 0，主结果不变。
- 报告新增附录 B：记录 FGM（ε=0.2，test MRR 0.2899→0.2915）、venue 类别加权
  与候选 embedding 的探索性结论。
- 类别加权/候选 embedding 的实验脚本、逐次结果与日志保留在 git 仓库，但通过
  `.gitattributes export-ignore` 不进入最终提交 ZIP。
- FGM 可选代码加入后，138 个单测与接口校验仍通过；默认 `fgm_eps=0`，
  提交包内的 12 方法主结果保持原值。

## v1.5 交付修订 — 2026-12-19 · 报告 / PPT / 讲稿与文档一致性

- 新增最终报告、18 页汇报 PPT 与逐页讲稿；`requirements.txt` 补上实际使用的 `scipy`，
  PPT 环境说明去掉未使用的 scikit-learn。
- 文档一致性审计修正：12 方法计数与基线定义、显著性主判据表述、§5.3 的 Holm p 值、
  TKY deep-ensemble 组合数（693）、`z_pop` 比例顺序、地点类目数、蒸馏 val/test 标注、
  特征组消融趋势、夏季签到趋势、冷桶结论等。
- 修正数据分布描述：TKY 并非"更分散/人均签到少"，实际是人均签到更多
  （249 vs 209）、头部地点和交通类目更集中（Train Station 35.0% vs NYC Bar 7.0%）；
  补充类目 ID 400/385 与清洗后 category_name 251/247 的计数差异。
- 复现链路修复：`run_final` 补 `snapshot --force`、`features --split train,val,test`、
  STRONG 发布网格（权重 0.25/0.5/1/2/4、k 10/30/60、refine）和 TKY HYBRID
  `--max-train 100000`；修复 `strong_ensemble_grid.csv` 覆盖另一城市、V2 最终选择
  误选 `v1_replica`、Holm 对 NaN 的误处理、tie 注释/测试名；V1/LR 的 `tbin`
  在少量 val/test 实例上的未来信息影响已在报告与泄漏清单中量化披露。
  另新增最终方法 HYBRID 的 Top-10 预测导出（`outputs/hybrid_predictions*.csv.gz`）。
- 在 commit f2a00b6 的干净克隆上完整重跑 `run_final.ps1`：退出码 0、接口校验 PASS、
  138 个单测 OK，耗时约 55 分钟；12 方法主指标表逐格一致，显著性 p 值与结论一致
  （精确 rank/CI 有极少量浮点/训练顺序差异）。
- 明确 `pdc/` 为本地过程记录（非交付物，不随包分发）；干净克隆与日志的表述改为与实际复核一致。
- 最终提交包由 `git archive HEAD` 生成到 `提交物/coursework_v1.4.zip`；包内不含
  `.git/`、原始数据、候选 NPZ、缓存、权重和 `logs/*.log`。
- 成员姓名/学号与汇报人仍待小组填写。

## v1.5 — 2026-12-19 · 整合轮：V2 / STRONG / HYBRID 并入统一注册表与三张表

**改了什么**

1. **方法注册表纳入三个新方法（单一真源）**
   - `src/method_registry.py` 的 `EXTRA_METHODS` 由 `["GRU","SEQ2","TRANSFORMER"]`
     扩展为 `["GRU","SEQ2","TRANSFORMER","V2","STRONG","HYBRID"]`，
     `METHODS` 变为 **12 个方法**。
   - 方法名**不含下划线**（注册表的 `_SIDE_FILE_RE` 只接受 `[A-Za-z0-9]+`）。
   - **排名文件归属核对结论（逐列看列名，不凭文件名猜）**：
     - `outputs/v1_ranks_hybrid_{CITY}_{split}.csv` 的 `rank_HYBRID` 列
       → 属于 **HYBRID**（GRU 用户向量 + 严格因果候选特征 → MLP 重排器）；
       其 test 指标（NYC MRR 0.2766 / TKY 0.2950）与 `outputs/strong_hybrid_grid.csv`
       的 `test_mrr` 逐位一致。
     - `outputs/v1_ranks_strong_{CITY}_{split}.csv` 的 `rank_STRONG` 列
       → 属于 **STRONG**（严格因果多方法 RRF 融合）；
       指标与 `outputs/strong_pooled_test.csv` 的 STRONG 行一致。
     - `outputs/v1_ranks_v2_{CITY}_{split}.csv` 的 `rank_V2` 列
       → 属于 **V2**（严格因果时间先验）。
     - `outputs/strong_ranks_pub_{CITY}_{split}.csv` 的 `rank_STRONGP` 列
       → 是 STRONG 的**带 tag 变体**（`--tag pub`），**不是 HYBRID**，
       且只有 NYC（缺 TKY），按“方法级闸门”整方法剔除，不注册。
     - `outputs/v1_ranks_distill_{CITY}_{split}.csv` 的 `rank_DISTILL` 列
       → 是蒸馏路线中间产物，不属于本轮要并入的三个方法，不注册。
   - 三个新方法的排名文件**已经**落在注册表约定名 `outputs/v1_ranks_<方法名>_{CITY}_{split}.csv`
     上（方法名小写），**无需重命名或复制**。

2. **三张共享表重算（48 / 72 / 12 行）**
   - `python src/step5_metrics.py` → `outputs/metrics_table.csv`（12 方法 × 2 城 × 2 split = 48 行）、
     `outputs/metrics_pooled_test.csv`（12 行）、`outputs/metrics_by_bucket.csv`（2 城 × 3 桶 × 12 方法 = 72 行）。
   - “方法级闸门”行为不变：缺任一城/任一 split 即整方法剔除并打汇总 WARN。
     本轮 12 个方法在 4 个 (city, split) 组合上全部齐备，**无 WARN**。
   - `python tools/check_interface.py` → **`interface check: PASS`**，
     `outputs/interface_check.json` 含全部 12 个方法键。

3. **图重算（fig3 / fig4 含新方法）**
   - `python src/plot_figures.py` → fig3 展示全部 12 个方法；
     fig4 按**合并 test MRR 排序取前 6**（HYBRID / V2 / STRONG / V1 / LR / FREQ），
     图注写明“展示 6/12 个方法”。选择规则由手写的优先级列表改为**按指标排序**
     （`src/plot_figures.py::select_bucket_methods` + `metric_rank`），
     这样新方法变强时会自动进入图里。

4. **显著性检验纳入新方法**
   - `src/step11_significance.py` 的 `PAIR_TABLE` 由 19 组扩展到 **41 组**
     （16 组核心 + 25 组扩展），新增 V1 vs HYBRID、V1 vs V2、V1 vs STRONG、
     HYBRID vs V2、HYBRID vs STRONG、V2 vs STRONG、FREQ vs HYBRID、
     TRANSFORMER vs HYBRID 等。
   - 重跑 → `outputs/significance_tests.csv`（**1640 行**）与 `outputs/significance_summary.md`。
   - 新增 `docs/SIGNIFICANCE.md`（中文）：方法与假设（配对检验、Bootstrap 与 Wilcoxon
     的前提与局限、效应量读法、多重比较）、真实结果表、**如实结论**。

5. **【交付阻塞项】单元测试 abort 修复**
   - 现象：`python -m unittest discover -s tests` **abort（exit 3）**——torch 与 scipy
     各带一份 Intel OpenMP 运行时（`libiomp5md.dll`），同进程加载两份时第二份拒绝初始化。
   - 原因：解包 `discover -s tests` 时 `-s tests` 被当作**顶层目录**，
     `tests/__init__.py` **根本不会被执行**，所以在 `__init__.py` 里设环境变量无效。
   - 修复：新增 `tests/_openmp_env.py`，在**任何 torch/scipy/numpy 导入之前**
     设置 `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"`（Intel 官方记录的
     duplicate-runtime 出口）；每个测试模块把它作为**第一个导入**引入
     （`try: from ._openmp_env import ... / except ImportError: from _openmp_env import ...`，
     两种解包方式都覆盖）。另建 `tests/__init__.py` 作为包标记（覆盖 `pytest`
     与从仓库根 `discover` 的场景）。
   - 回归测试：新增 `tests/test_openmp_env.py`（5 个用例），断言
     ① 环境变量已生效；② 每个测试模块都在重库导入之前引入守卫；
     ③ 子进程里 torch + scipy 同进程加载不 abort。

6. **一键复现接线**
   - `run_final.sh` / `run_final.ps1` 纳入新步骤，顺序：
     `step0 → step3 → step4(fit/apply) → step7(fit/apply) → step8(fit/apply)
      → step9(STRONG+HYBRID) → step10(V2) → step5 → step11 → merge → pack
      → check_interface → plot`。
   - **step5 排在其所有产出排名文件的步骤之后**（step4/7/8/9/10）。
   - 每步写独立日志到 `logs/`。
   - **幂等**：step9 的 `ensemble`/`hybrid` 与 step10 的 `ablate` 这三条训练路线
     由**排名文件是否存在**来守卫（新增 `run_if_missing` / `Invoke-PythonIfMissing`），
     重跑不会覆盖已有正确产物，也不会重训模型；全新克隆（无产物）则从零跑通。
   - `step9 features` 与 `step10 cache` 本身自带缓存版本检查，天然幂等。

**v1.5 test 结果（合并两城，n=113,893，全实例分母；来自重算后的 `outputs/`）**

| 方法 | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| **HYBRID** | **0.1872** | **0.4095** | **0.4999** | **0.2899** |
| STRONG | 0.1595 | 0.3562 | 0.4512 | 0.2530 |
| V2 | 0.1508 | 0.3677 | 0.4691 | 0.2530 |
| V1 | 0.1510 | 0.3672 | 0.4675 | 0.2526 |
| LR | 0.1427 | 0.3741 | 0.4780 | 0.2498 |
| FREQ | 0.1449 | 0.3626 | 0.4706 | 0.2489 |
| TF | 0.1388 | 0.3592 | 0.4648 | 0.2439 |
| TRANSFORMER | 0.1308 | 0.2762 | 0.3372 | 0.2030 |
| SEQ2 | 0.1171 | 0.2702 | 0.3378 | 0.1927 |
| GRU | 0.1115 | 0.2558 | 0.3235 | 0.1838 |
| REC | 0.0603 | 0.2478 | 0.3718 | 0.1552 |
| POP | 0.0174 | 0.0620 | 0.0821 | 0.0432 |

候选召回：NYC test 0.7030 / TKY test 0.7636 / 合并 0.7468（**所有方法共用同一候选集**）。

**显著性结论（如实）**

- **HYBRID vs V1 显著**：Δ(MRR) = +0.0373，95% CI [+0.0359, +0.0387]，
  Wilcoxon p < 1e−300（数值下溢），Holm 校正后同样显著，d_z = 0.153、r_rb = 0.239，
  两检验一致。相对 V1 的 MRR 提升 **+14.8%**。
- **但优势集中在 hot 用户**：NYC 的 **cold 桶上 V1 vs HYBRID 不显著**
  （Δ = −0.0023，CI [−0.0057, +0.0010]，p(Holm) = 0.597），warm 桶也不显著；
  hot 桶显著（d_z = 0.194）。
- **V2 vs V1 统计显著但幅度可忽略**：Δ = 0.0004 MRR，d_z = 0.016。
- **V2 vs STRONG 不显著**（CI 含 0，两检验不一致，d_z ≈ 0）。
- **V1 vs STRONG 在 NYC 上不显著**（p = 0.534）。

**文档**

- 新增 `docs/SIGNIFICANCE.md`（方法与假设、真实结果表、如实结论、局限）。
- `README.md` / `CHANGELOG.md` / `PROJECT_SPEC.md` / `HANDOVER_README.md` /
  `docs/COURSE_REQUIREMENTS.md` 统一更新到 **v1.5**，所有数字取自本轮重算的 `outputs/`。

---

## v1.3 — 2026-12-17 · 对齐课程 “下一地点推荐” 任务书

**改了什么**

1. **修正预测时刻口径（最重要）**
   - 课程任务书要求：只根据“截至当前的历史签到记录（地点和时间）”预测下一地点。
   - v1.2 及以前把 `prediction_time`（目标签到真实时刻）用于时段、热度、候选生成；这是“知道下一次签到时间”的假设，不符合任务书。
   - v1.3 新增 `query_time` = 该实例最后一条历史签到的时刻；所有特征、候选、排序只使用截至 `query_time` 可见的信息。`prediction_time` 只用于时间切分与评价。
2. **接口更新**
   - `data/final/{train,val,test}.csv(.gz)` 新增 `query_time`；`outputs/candidates/*.npz` 新增 `query_time`，原 `time` 保留为目标时刻。
   - `outputs/v1_predictions*.csv.gz` 新增 `query_time`。
   - 候选生成、`step3b`、`step4`、`step6`、探测脚本都改为按 `query_time` 读取（含最后一条历史签到）。
   - 因接口变化，旧版候选集 NPZ 必须由 `step3_candidates.py` 重新生成。
3. **评测透明化**
   - `step5_metrics.py` 增加 V1 的单模型阶段 `LR` 行；完整表显示 LR 在 R@5/R@10 上强于 V1，V1 主要在 R@1/MRR 上领先。
   - 该取舍已写入 README、报告、方法卡和交接文档；不再把 TF 称为“最强基线”。
4. **重跑**
   - 候选集、两城 V1 权重、val/test 排名、指标、预测、分桶、候选 sweep、特征消融、图全部按 v1.3 重新生成。
   - `step6_ablation.py` 缓存版本升级到 `v3-2026-12`，避免复用 v1.2 特征。
   - 修复候选策略消融图（图 6）的分组筛选：补齐 `freq+spatial`、`freq+popular` 两个策略条。

**v1.3 test 结果（合并两城，n=113,893，全实例分母）**

| 方法 | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| FREQ | 0.1449 | 0.3626 | 0.4706 | 0.2489 |
| TF | 0.1388 | 0.3592 | 0.4648 | 0.2439 |
| LR（V1 单模型阶段） | 0.1427 | **0.3741** | **0.4780** | 0.2498 |
| **V1** | **0.1510** | 0.3672 | 0.4675 | **0.2526** |

候选召回：NYC test 0.7030 / TKY test 0.7636 / 合并 0.7468。

- V1 的 R@1/MRR 在两城最佳；但 R@5/R@10 上单模型 LR 更强，部分指标 FREQ 也更强；不再把 TF 称为“最强基线”。
- 与 v1.2 相比绝对数下降，主因是移除了目标签到时刻特征并改用因果候选，不能解读为模型退化。
- 单阶段特征消融显示纯频次最强；在因果时间锚下，新增 recency/本地时段/空间等特征没有稳定 Top-1 增益，需下一阶段重新设计时序特征。

**文档/任务对照**

- 新增 `docs/COURSE_REQUIREMENTS.md`，逐条对应课程任务书的输入输出、数据、方法和提交要求。
- 文档统一到 v1.3；明确 `prediction_time` 只用于切分/评价。

**接口/结果影响**

- 字段名只新增不改；`query_time` 语义已进入 `PROJECT_SPEC.md` 与 `DATA_DICTIONARY.md`。
- V1 不再是在所有 Top-k 指标上占优的方法；报告已改为按指标拆分结论。
- 仍在文档中记录的残留风险：候选存在性用全量 `first_ts`、`tbin` 训练窗口先验对训练早期实例非严格因果、同一用户同秒并发签到保留并列记录。

## v1.2 — 2026-12-17 · 代码审计修复

**改了什么**

1. **评测分母修正（最重要）**
   - `src/step5_metrics.py`：Recall@k / MRR 改为在**全部实例**上计算，候选未命中（rank=0）按失败计；候选召回率仍单独报告。v1.1 的代码实际在候选命中实例上计算，与 `PROJECT_SPEC` 不一致。
   - `src/step4_methods.py` 的 val 融合权重网格也同步改为全实例口径。
   - 重算 `outputs/metrics_table.csv`、`metrics_by_bucket.csv`、`metrics_pooled_test.csv`、`v1_metrics.csv`、`logs/metrics_summary.json`、`v1_predictions*.csv.gz` 和全部图。
2. **时区修正**
   - `poi_common.local_week_bins()` 新增 NYC `America/New_York` / TKY `Asia/Tokyo` 的本地星期-小时分箱；`CityData` 的 `time`/`tbin`/TF 特征改用本地时段，不再用 UTC 冒充本地时间。
   - `epoch_s()` 改为先归一化到 UTC 再去时区，兼容 pandas 3 的 `datetime64[us]`。
3. **候选集与 sweep 一致性**
   - REPEAT 同频次按“最近访问时间”降序；SPATIAL 改按 Haversine 距离升序。
   - `step3b_sweep.py` 与 `tools/probe_candidates.py` 修复残留的 `dday <= day` 同日未来问题；probe 的时间转换改用 `epoch_s()`。
   - 重新生成两城 train/val/test 候选集、`logs/candidate_sweep_NYC.json`、图 6。
   - 重跑特征组消融并更新 `logs/ablation_*.json`、图 5；`step6_ablation.py` 同时输出全实例与候选命中子集指标。
   - 移除未文档化且已过期的 `outputs/candidates/NYC_test.csv` 全量文本转储；候选集统一以 NPZ + `_sample.csv` 交付。
4. **训练逻辑**
   - 两阶段 LR 的第二阶段硬负样本按标准化后的 stage-1 分数选择，不再用未标准化的 `f @ w`。
   - `BLEND_W` 默认值改为最终采用的 `1.0`。
5. **分桶口径**
   - `step5_metrics.py` 改为按用户的**训练窗口签到数**三分位分桶，不再使用测试期实例数。
6. **历史严格早于目标时刻**
   - `step2_build.py` 用 `np.searchsorted(..., side="left")` 构造严格早于 `prediction_time` 的历史；`hist_len` 记录严格早于目标的签到条数。
   - 新增 `tools/rebuild_histories.py`，修复旧版分发文件中 186 行历史末项到达目标时刻的记录（train 122、val 43、test 21）；保留原实例集合，仅修 `hist_sequence`/`hist_times`/`hist_len`。
7. **可复现与工程化**
   - 新增 `src/step0_bootstrap.py`：从 `data/final/*.csv.gz` 重建 `data/processed`、`data/splits`、`venues_*.csv`；新增 `data/final/venues.csv.gz`。
   - 重写 `run_final.sh`：支持干净克隆；在核心流程中重新训练两城并重算全部指标；`RUN_ABLATION=1` 可额外重跑候选 sweep/特征消融。
   - 新增 Windows 原生 `run_final.ps1`；`.gitattributes` 固定 shell 脚本 LF 并标记压缩文件为二进制。
   - 新增 `tools/pack_outputs.py`、`tools/check_interface.py`、`requirements.txt`（含 Windows 时区数据包 `tzdata`）、`tests/test_core.py`。
8. **文档**
   - README、HANDOVER、PROJECT_SPEC、METHODS、METHOD_CARD、EXPERIMENTS、ABLATION、CANDIDATE_DEFINITION、LEAKAGE_CHECK、COMPLIANCE_CHECK、DATA_DICTIONARY、V1_FINAL_REPORT 等同步到 v1.2。

**新口径下的 test 主结果（合并两城，n=113,893）**

| 方法 | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| POP | 0.0174 | 0.0620 | 0.0821 | 0.0433 |
| REC | 0.0603 | 0.2478 | 0.3719 | 0.1554 |
| FREQ | 0.1449 | 0.3626 | 0.4706 | 0.2491 |
| TF | 0.1529 | 0.3650 | 0.4674 | 0.2550 |
| **V1** | **0.1623** | **0.3783** | **0.4745** | **0.2643** |

候选召回：NYC test 0.7228 / TKY test 0.7784 / 合并 0.7630。相对 v1.1，绝对数下降来自分母修正，不能解读为模型退化。

**接口影响**

- 字段名不变；`hist_times` 的语义修正为“严格早于 prediction_time”，train/val/test 的 hists 有 186 行修复。
- 候选集内容因平局规则/距离排序有极小幅变化；`outputs/candidates/*.npz` 不随仓库分发，需由 `step3_candidates.py` 生成。
- 新增 `data/final/venues.csv.gz`、`outputs/interface_check.json`。

**仍未决定的事项**

- `prediction_time` 当前等于目标下一次签到的发生时刻，模型会使用该时刻做时段/热度特征。若任务要求“下一次签到时间也未知”的严格在线设定，需要重新定义协议并重做特征，不能只靠局部补丁。（**v1.3 已按课程任务书改为 query_time 并重跑，见上**）

## v1.1 — 2026-12-16 · 成员 1

**改了什么**

1. **热门统计改为严格"预测时刻之前"**（合规修复）
   - `src/step3_candidates.py`：候选热门池的累计计数从 `dday <= day` 改为 `dday < day`，即只使用**早于当天**的签到。
   - `src/step4_methods.py`：`pop` 特征的 `cum_day` 同样改为只累计早于当天（此前会把预测时刻同日、但时间在 t 之后的签到算进热度，属于"同日未来信息"）。
   - 原因：全组规则"预测只能使用预测时刻之前的信息"。
2. 重新生成 `outputs/candidates/*`（两城 train/val/test）、重训 `logs/weights_v1_*.json`、重算 `outputs/metrics_table.csv`、`metrics_by_bucket.csv`、`v1_metrics.csv`、`v1_predictions*.csv`。
3. 文档数字同步更新（README、METHODS、METHOD_CARD、EXPERIMENTS、ABLATION_ANALYSIS、V1_FINAL_REPORT、CANDIDATE_DEFINITION、HANDOVER_BRIEF）。
4. 新增 `PROJECT_SPEC.md`、`CHANGELOG.md`、`docs/COMPLIANCE_CHECK.md`。

**数字变化（幅度很小，结论不变）**

| 指标（test，合并） | v1.0 | v1.1 |
|---|---|---|
| 候选召回率 | 0.7618 | 0.7616 |
| TF R@1 / R@5 / R@10 / MRR | 0.2015 / 0.4788 / 0.6135 / 0.3349 | 0.2015 / 0.4789 / 0.6136 / 0.3350 |
| V1 R@1 / R@5 / R@10 / MRR | 0.2139 / 0.5005 / 0.6258 / 0.3475 | 0.2138 / 0.4994 / 0.6250 / 0.3474 |

**接口影响**：接口 A 的**字段、划分、候选集口径均未变化**；仅数值（候选集内容与指标）有极小幅变化。接收方无需改代码，重跑评测即可复现。

**未做**：特征组消融（`outputs/cache/`）未随 v1.1 重跑，`docs/ABLATION_ANALYSIS.md` 的消融数字基于 v1.0 候选集，差异 <0.15pt，文中已注明。

## v1.0 — 2026-12-15 · 成员 1（首次冻结）

- 数据清洗、城市级编号、按时间 70/15/15 划分；点对点实例（历史 ≤30 条）。
- 候选集 K=300（重复/空间/热门）；4 个基线（POP/FREQ/REC/TF）。
- V1：11 维特征 + 两阶段 LR + 与 TF 的 RRF 融合（w=1）。
- 指标：Recall@1/5/10、MRR、候选召回、分桶；文档与图。
- 首次冻结接口 A 与候选集定义。

## 后续（未开始，占位）

- v2 — 成员 2：序列模型（GRU/Transformer）接入接口 A。
- v3 — 成员 3：时间维度增强 / 冷启动分析。
- v4 — 成员 4：配对 bootstrap 显著性检验 + 最终报告。
