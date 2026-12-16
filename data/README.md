# 数据说明

本目录只随仓库分发压缩后的接口文件（体积考虑，未压缩 CSV 与原始 Foursquare 数据不入库）：

| 文件 | 说明 | 解压 |
|---|---|---|
| `final/train.csv.gz` | 训练实例（成员 1 输出接口 A） | `gzip -dk final/train.csv.gz` |
| `final/val.csv.gz` | 验证实例 | 同上 |
| `final/test.csv.gz` | 测试实例 | 同上 |
| `final/venues.csv` | 地点表（venue_id / 坐标 / 类目 / 城市） | — |
| `final/processed_checkins.csv.gz` | 两城清洗后全量签到（82 MB → 19 MB） | `gzip -dk final/processed_checkins.csv.gz` |

`raw/` 原始 Foursquare 数据与未压缩 CSV 不随仓库分发；需要时按 `src/step2_clean.py` 从原始包重建，或向成员 1 索取。

字段与口径见 `PROJECT_SPEC.md`；候选集重建见 `src/step3_candidates.py`（约 10 分钟）。
