# 数据字典（DATA DICTIONARY）

本文件说明 V1 阶段所有数据文件的字段含义、取值约定与编码规则。**组员 2/3/4 请以本文件为准**，不要自行改动字段名或编码方式。

## 1. 原始数据

`data/raw/dataset_TSMC2014_NYC.csv`、`data/raw/dataset_TSMC2014_TKY.csv`

来源：Foursquare 全球签到数据集（Yang, Zhang, Qu 2014 发布的 TSMC2014 版本；本次从 HuggingFace 镜像获取的 CSV 转存版）。8 列，无表头以外的额外字段：

| 原始列名 | 含义 | 示例 |
|---|---|---|
| userId | 用户 ID（匿名串） | `4bbc5648afe1b7134743304b` 之类的 venue 侧 ID；用户列是纯数字串 |
| venueId | 地点 ID | `4b5a7486f964a52027c628e3` |
| venueCategoryId | 地点类目 ID | `4bf58dd8d48988d16e941735` |
| venueCategory | 地点类目名 | `Fast Food Restaurant` |
| latitude / longitude | 地点坐标（WGS84） | `35.67046494` / `139.768348` |
| timezoneOffset | 时区偏移（分钟） | `540`（东京 UTC+9） |
| utcTimestamp | 签到时间（UTC） | `Sat Feb 16 02:35:17 +0000 2013` |

覆盖范围：2012-04-03 ~ 2013-02-16，NYC 227,427 条 / TKY 573,702 条签到。

## 2. 处理后数据 `data/final/processed_checkins.csv`

一条记录 = 一次有效签到（一人一地一时点）。列：

| 列 | 类型 | 说明 |
|---|---|---|
| user_id | str | 原始 userId |
| venue_id | str | 原始 venueId |
| timestamp | str | UTC ISO8601，如 `2012-04-07T23:33:08Z` |
| lat / lon | float | 地点坐标（同一 venue 取中位数） |
| city | str | `NYC` / `TKY` |
| user_index | int | 城市内用户整数编号（0 起，按 user_id 排序） |
| venue_index | int | 城市内地点整数编号（0 起，按 venue_id 排序）**候选集与预测全部使用这个编号** |
| category_name | str | 地点类目名 |
| split_window | str | 该签到所属全局时间窗口：`train` / `val` / `test` |

⚠️ `user_index` 与 `venue_index` **只在同一城市内唯一**。合并后的文件里出现重复编号是正常的；跨城市取地点请用 `(city, venue_index)`。

`data/final/venues.csv`：`venue_index, venue_id, lat, lon, n_checkins, city`，是整数编号 ↔ 真实 venue id 的唯一映射表。

## 3. 数据集划分 `data/final/{train,val,test}.csv`

每一行是一个**预测实例**：用该用户 `prediction_time` 之前的历史，预测下一次签到地点。

| 列 | 说明 |
|---|---|
| user_id | 原始用户 ID |
| hist_sequence | 历史地点序列，`venue_index` 空格分隔，**按时间先后排列**，最多 30 个 |
| prediction_time | 预测时刻（UTC ISO8601），即下一次签到的实际时间 |
| true_location | 真值地点 `venue_index` |
| hist_times | 与 `hist_sequence` 一一对应的 UTC 秒级时间戳，空格分隔 |
| hist_len | 该用户在第几次签到时产生的实例（1 起） |
| city | `NYC` / `TKY` |

划分方式：**按全局时间切分**，train = 最早 70%，val = 7 0%~85%，test = 最后 15%（两城分别切分）。禁止随机打乱——随机切分会让"未来"进入训练。

## 4. 候选集 `outputs/candidates/<CITY>_<split>.npz`

| 键 | 形状 | 说明 |
|---|---|---|
| inst | (N,) int32 | 实例编号，与对应 `<CITY>_<split>.csv` 的行序一致 |
| user | (N,) int32 | 原始 user_id 转 int |
| time | (N,) int64 | 预测时刻，UTC 秒 |
| true | (N,) int32 | 真值 `venue_index` |
| cand | (M,) int32 | 所有实例候选地点扁平拼接（每个实例 0~300 个） |
| ptr | (N+1,) int64 | 第 i 个实例的候选 = `cand[ptr[i]:ptr[i+1]]` |

读取示例见 `src/step4_methods.py::load_split`。另有 `_sample.csv`（前 2000 行，便于肉眼检查）。

## 5. 预测与指标

- `outputs/v1_predictions.csv`：`user_id, prediction_time, true_location, city, rank1..rank10, true_rank`。`true_location`、`rankK` 均为**真实 venue_id 字符串**（已从 venue_index 反查），`true_rank` 为 V1 方法下真值的排名（0 表示真值不在候选集中）。
- `outputs/v1_ranks_<CITY>_<split>.csv`：中间产物，5 个方法在同一实例上的排名，供消融分析。
- `outputs/v1_metrics.csv`：接口文件，`metric,value` 两列（test 划分、V1 方法、两城合并）。
- `outputs/metrics_table.csv`：`city,split,method,n,recall@1,recall@5,recall@10,mrr,candidate_recall`。

## 6. 时间与单位约定

- 所有时间戳一律 **UTC**，存储为 ISO8601 字符串（`...Z`）或 UTC 秒。
- pandas ≥ 3.0 的 datetime 精度是 `datetime64[us]`，**不要**用 `astype("int64")//1e9` 取秒，统一用 `poi_common.epoch_s()`。
- 距离单位 km；时区在建模时使用 UTC（数据本身不带本地时区字段，详见 LEAKAGE_CHECK.md 的说明）。