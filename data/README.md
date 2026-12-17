# 数据说明

仓库只分发压缩后的接口文件，原始 Foursquare 数据、未压缩 CSV 和体量较大的
候选集/中间文件不进入 Git：

| 文件 | 说明 | 解压/生成 |
|---|---|---|
| `final/train.csv.gz` | 训练实例（接口 A） | `gzip -dk final/train.csv.gz` |
| `final/val.csv.gz` | 验证实例 | 同上 |
| `final/test.csv.gz` | 测试实例 | 同上 |
| `final/processed_checkins.csv.gz` | 两城清洗后全量签到 | 同上 |
| `final/venues.csv.gz` | `venue_index` ↔ `venue_id`/坐标映射 | 同上 |

## 从压缩接口重建工作目录

`data/raw/`、`data/processed/` 和 `data/splits/` 不入库。干净克隆后先运行：

```bash
python src/step0_bootstrap.py --force
```

它会解压 `data/final/{processed_checkins,train,val,test}.csv.gz`，并按
`data/final/processed_checkins.csv` 和 `data/final/{train,val,test}.csv`
重建（同时生成）：

```
data/processed/processed_<CITY>.csv
data/processed/venues_<CITY>.csv
data/splits/<CITY>_{train,val,test}.csv
data/final/venues.csv
```

随后 `src/step3_candidates.py` 生成候选集 NPZ；这些 NPZ 是下游模型的主接口，
因为体积较大，默认不随仓库分发。完整流程见根目录 `run_final.sh`。

原始 Foursquare CSV 仍可放入 `data/raw/` 后运行 `src/step2_build.py` 从源头重建；
原始下载来源见 `docs/DATA_AUDIT.md`。日常复现不需要原始数据。

字段与口径见 `PROJECT_SPEC.md`；候选集定义见 `docs/CANDIDATE_DEFINITION.md`。
