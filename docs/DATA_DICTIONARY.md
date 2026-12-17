# 数据字典（DATA DICTIONARY）

本文件说明 v1.3 所有数据文件的字段、取值与编码。**成员 2/3/4 请以本文件为准**，不要自行改动字段名或编码方式。

## 1. 原始数据（可选）

`data/raw/dataset_TSMC2014_NYC.csv`、`data/raw/dataset_TSMC2014_TKY.csv`
（原始数据不随仓库分发；下载与放置见 `docs/DATA_AUDIT.md`）。

来源：Foursquare TSMC2014（Yang, Zhang, Qu 2014）。8 列：

| 原始列名 | 含义 | 示例 |
|---|---|---|
| userId | 用户 ID | `1` 等 |
| venueId | 地点 ID | `4b5a7486f964a52027c628e3` |
| venueCategoryId | 地点类目 ID | `4bf58dd8d48988d16e941735` |
| venueCategory | 地点类目名 | `Fast Food Restaurant` |
| latitude / longitude | 地点坐标（WGS84） | `35.67046494` / `139.768348` |
| timezoneOffset | 时区偏移（分钟） | `540`（东京 UTC+9） |
| utcTimestamp | 签到时间（UTC） | `Sat Feb 16 02:35:17 +0000 2013` |

仓库分发的接口使用城市 IANA 时区换算本地时段（NYC `America/New_York`、TKY `Asia/Tokyo`），不依赖原始 `timezoneOffset` 列。

## 2. 处理后签到 `data/final/processed_checkins.csv.gz`

压缩文件由 `step0_bootstrap.py` 解压为 `processed_checkins.csv`。列：

| 列 | 类型 | 说明 |
|---|---|---|
| user_id | int | 用户 ID（原数据中为用户数字串，落盘为 int） |
| venue_id | str | 原始 venueId |
| timestamp | str | UTC ISO8601，如 `2012-04-07T23:33:08Z` |
| lat / lon | float | 该次签到的坐标；地点表中另存同一 venue 的中位数坐标 |
| city | str | `NYC` / `TKY` |
| user_index | int | 城市内用户整数编号（0 起，按 user_id 排序） |
| venue_index | int | 城市内地点整数编号（0 起，按 venue_id 排序） |
| category_name | str | 地点类目名 |
| split_window | str | 该签到所属全局时间窗口：`train` / `val` / `test` |

⚠️ `user_index` 与 `venue_index` **只在同一城市内唯一**。跨城市取地点请用 `(city, venue_index)`。

`data/final/venues.csv.gz`（解压为 `venues.csv`）：
`venue_index, venue_id, lat, lon, n_checkins, city`，是整数编号 ↔ 真实 venue id 的唯一映射表。

## 3. 实例 `data/final/{train,val,test}.csv.gz`

每一行是一个预测实例：用该用户截至 `query_time` 的历史，预测下一次签到地点。
`prediction_time` 是目标签到的真实时间，只用于切分与评价，不是特征输入。

| 列 | 说明 |
|---|---|
| user_id | 原始用户 ID |
| hist_sequence | 历史地点序列，`venue_index` 空格分隔，按时间先后排列，最多 30 个 |
| query_time | 当前查询时刻（UTC ISO8601），等于最后一条历史签到的时刻 |
| prediction_time | 目标签到的真实时刻（UTC ISO8601），仅用于切分/评价 |
| true_location | 真值地点 `venue_index`（只用于评价） |
| hist_times | 与 `hist_sequence` 一一对应的 UTC 秒，非降序，且每一项都严格 `< prediction_time` |
| hist_len | 严格早于 `prediction_time` 的历史签到条数（未按 30 截断） |
| split | `train` / `val` / `test` |
| city | `NYC` / `TKY` |

同一用户同一秒的不同地点签到可能同时存在；历史允许时间并列，但不会包含目标秒的记录。
`query_time` 必定严格早于 `prediction_time`，且等于 `hist_times` 的最后一项。

## 4. 候选集 `outputs/candidates/<CITY>_<split>.npz`

字段见 `docs/CANDIDATE_DEFINITION.md`。NPZ 体积较大，不随仓库分发；候选集生成命令为：

```bash
python src/step0_bootstrap.py
python src/step3_candidates.py NYC   # TKY 同理
```

另有 `_sample.csv`（前 2000 行，可读）。

## 5. 预测与指标

- `outputs/v1_predictions.csv.gz`：`user_id, query_time, prediction_time, true_location, city, rank1..rank10, true_rank`。
  `true_location`/`rankK` 均为真实 `venue_id`；`true_rank` 是 V1 下真值排名，0 表示真值不在候选集。
- `outputs/v1_predictions_val.csv.gz`：验证集同格式。
- `outputs/v1_ranks_<CITY>_<split>.csv`：各方法在同一实例上的排名，供配对检验/消融用。
- `outputs/v1_metrics.csv`：`metric,value` 两列，含 test 全实例指标。
- `outputs/metrics_table.csv`：`city,split,method,n,candidate_recall,recall_at_1,recall_at_5,recall_at_10,mrr`。
- `outputs/metrics_by_bucket.csv`：按训练窗口活跃度分桶的指标。
- `outputs/interface_check.json`：接口/指标自动验收结果。

**口径**：`n` 是该城市/窗口的全部实例数；Recall@k 与 MRR 的分母也是 `n`，候选 miss（rank=0）按失败计。
`candidate_recall` 单独统计。

## 6. 时间与单位约定

- 所有时间戳一律 **UTC**；本地时段特征按城市 IANA 时区换算（含夏令时），
  一周内的 3 小时桶共 56 个（周一到周日 × 8）。
- 模型特征/候选只使用 `query_time` 及更早的数据；`prediction_time` 不是输入。
- pandas ≥ 3 的 datetime 精度可能是 `datetime64[us]`；统一用 `poi_common.epoch_s()` 取秒。
- 距离单位 km；候选空间半径 1.5km，排序用 Haversine 距离。
