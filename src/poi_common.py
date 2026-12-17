"""Shared utilities for the V1 next-POI pipeline (member 1).

Dataset: Foursquare TSMC2014 (Yang et al.), NYC / TKY subsets.
Raw files are the 8-column CSV copies of dataset_TSMC2014_{NYC,TKY}.txt:

    userId, venueId, venueCategoryId, venueCategory,
    latitude, longitude, timezoneOffset, utcTimestamp
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
PROC_DIR = os.path.join(ROOT, "data", "processed")
SPLIT_DIR = os.path.join(ROOT, "data", "splits")
FINAL_DIR = os.path.join(ROOT, "data", "final")
OUT_DIR = os.path.join(ROOT, "outputs")
LOG_DIR = os.path.join(ROOT, "logs")

for _d in (PROC_DIR, SPLIT_DIR, OUT_DIR, LOG_DIR):
    os.makedirs(_d, exist_ok=True)

RAW_FILES = {
    "NYC": os.path.join(RAW_DIR, "dataset_TSMC2014_NYC.csv"),
    "TKY": os.path.join(RAW_DIR, "dataset_TSMC2014_TKY.csv"),
}

# Time split fractions of the whole observation window (member 1 freezes these).
TRAIN_FRAC = 0.70
VAL_FRAC = 0.85  # val ends here, test is the remaining 15%

# A user needs at least this many training check-ins to build a history.
MIN_TRAIN_CHECKINS = 5
# A prediction instance needs a history of at least this length.
MIN_HISTORY = 3

R_EARTH_KM = 6371.0088

# IANA timezones used for local-time features.  The distributed CSV.GZ files
# intentionally do not carry timezoneOffset, so deriving local time from the
# city (including the correct DST rule) is the reproducible default.
CITY_TZ = {
    "NYC": "America/New_York",
    "TKY": "Asia/Tokyo",
}

BIN_HOURS = 3
N_BINS = 7 * 24 // BIN_HOURS


def local_week_bins(ts, city: str) -> "np.ndarray":
    """Map UTC epoch seconds to 3-hour bins of the *local* week (0..55).

    The original v1.0 code used UTC weekday/hour even though the reports
    described local-time features.  Use the city timezone (DST included) so
    New York and Tokyo schedules are represented correctly.
    """
    arr = np.asarray(ts, dtype=np.int64)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    try:
        tz = CITY_TZ[city]
    except KeyError as exc:
        raise ValueError(f"unknown city timezone: {city!r}") from exc
    dt = pd.to_datetime(arr, unit="s", utc=True).tz_convert(tz)
    wd = dt.dayofweek.to_numpy(dtype=np.int64)
    hour = dt.hour.to_numpy(dtype=np.int64)
    return ((wd * 24 + hour) // BIN_HOURS).astype(np.int64)


def load_raw(city: str) -> pd.DataFrame:
    path = RAW_FILES[city]
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    rename = {
        "userId": "user_id",
        "venueId": "venue_id",
        "venueCategoryId": "category_id",
        "venueCategory": "category_name",
        "latitude": "lat",
        "longitude": "lon",
        "timezoneOffset": "tz_offset",
        "utcTimestamp": "timestamp_raw",
    }
    df = df.rename(columns=rename)
    for col in ("lat", "lon", "tz_offset"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_datetime(
        df["timestamp_raw"], format="%a %b %d %H:%M:%S %z %Y", utc=True, errors="coerce"
    )
    df["city"] = city
    return df


def epoch_s(series) -> "np.ndarray":
    """UTC epoch seconds. pandas>=3 keeps datetime64[us], so astype('int64')//1e9 is wrong."""
    s = pd.Series(series)
    if s.dt.tz is None:
        s = s.dt.tz_localize("UTC")
    else:
        s = s.dt.tz_convert("UTC")
    s = s.dt.tz_localize(None)
    return s.to_numpy().astype("datetime64[s]").astype("int64")


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * R_EARTH_KM * np.arcsin(np.sqrt(a))


def save_json(obj, name: str):
    path = os.path.join(LOG_DIR, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    return path


@dataclass
class VenueTable:
    """Fixed venue metadata (id -> coordinates), built from the full clean data."""

    ids: np.ndarray          # (V,) venue id strings
    lat: np.ndarray
    lon: np.ndarray
    index: dict

    @classmethod
    def build(cls, df: pd.DataFrame) -> "VenueTable":
        # Median coordinates per venue: a venue keeps one logical position.
        g = df.groupby("venue_id")[["lat", "lon"]].median().reset_index()
        g = g.sort_values("venue_id").reset_index(drop=True)
        return cls(
            ids=g["venue_id"].to_numpy(),
            lat=g["lat"].to_numpy(dtype=float),
            lon=g["lon"].to_numpy(dtype=float),
            index={v: i for i, v in enumerate(g["venue_id"])},
        )


class GridIndex:
    """Coarse lat/lon grid for fast radius queries (cell ~1.1 km at the equator)."""

    def __init__(self, lat: np.ndarray, lon: np.ndarray, cell: float = 0.01):
        self.lat = lat
        self.lon = lon
        self.cell = cell
        self.cells: dict[tuple[int, int], list[int]] = {}
        for i, (a, b) in enumerate(zip(lat, lon)):
            self.cells.setdefault((int(a // cell), int(b // cell)), []).append(i)
        self.offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]

    def within(self, lat: float, lon: float, radius_km: float) -> np.ndarray:
        reach = int(np.ceil(radius_km / 111.0 / self.cell)) + 1
        cx, cy = int(lat // self.cell), int(lon // self.cell)
        cand = []
        for dx in range(-reach, reach + 1):
            for dy in range(-reach, reach + 1):
                cand.extend(self.cells.get((cx + dx, cy + dy), ()))
        if not cand:
            return np.empty(0, dtype=int)
        cand = np.asarray(cand, dtype=int)
        d = haversine_km(lat, lon, self.lat[cand], self.lon[cand])
        return cand[d <= radius_km]
