"""
Phase 0 -- Data Preparation
Loads orrery_features_dataset.csv (already has planetary features),
cleans it, time-splits train/test, and saves to data/.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# ── Paths ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
RAW_FEATURES = ROOT / "datasets/prepared/orrery_features_dataset.csv"
RAW_LABELS   = ROOT / "datasets/prepared/forecast_labels_all.csv"
OUT_DIR      = ROOT / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load ─────────────────────────────────────────────────────────────────────
print("Loading features dataset ...")
df = pd.read_csv(RAW_FEATURES, low_memory=False)
print(f"  Rows: {len(df):,}  Cols: {len(df.columns)}")

labels = pd.read_csv(RAW_LABELS, low_memory=False)
print(f"  Label rows: {len(labels):,}")

# ── Parse dates ───────────────────────────────────────────────────────────────
df["as_of_date"]     = pd.to_datetime(df["as_of_date"], errors="coerce")
labels["as_of_date"] = pd.to_datetime(labels["as_of_date"], errors="coerce")

# ── Merge on (as_of_date, event_class, geography, horizon_days) ───────────────
# features already has actual_outcome; we use the labels file only for
# evidence_event_ids if needed -- features is self-contained
df = df.dropna(subset=["as_of_date", "actual_outcome"])
df = df.sort_values("as_of_date").reset_index(drop=True)

# ── Clean ─────────────────────────────────────────────────────────────────────
print("Cleaning ...")
initial = len(df)

# Deduplicate
df = df.drop_duplicates(subset=["as_of_date", "event_class", "geography", "horizon_days"])
print(f"  After dedup: {len(df):,}  (removed {initial - len(df):,})")

# Drop rows where target is NaN
df = df.dropna(subset=["actual_outcome"])
df["actual_outcome"] = df["actual_outcome"].astype(int)

# ── Feature engineering ───────────────────────────────────────────────────────
print("Engineering features ...")

# Time features
df["year"]       = df["as_of_date"].dt.year
df["month"]      = df["as_of_date"].dt.month
df["quarter"]    = df["as_of_date"].dt.quarter
df["day_of_year"] = df["as_of_date"].dt.dayofyear

# Encode categorical columns
PLANET_SIGNS = ["Sun_sign","Moon_sign","Mercury_sign","Venus_sign","Mars_sign",
                "Jupiter_sign","Saturn_sign","Rahu_sign","Ketu_sign"]
ASPECT_COL   = ["aspect_mars_saturn"]
CAT_COLS     = ["event_class","geography"] + PLANET_SIGNS + ASPECT_COL

for col in CAT_COLS:
    if col in df.columns:
        df[col] = df[col].astype("category").cat.codes

# Fill numeric NaNs with median
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

# ── Define feature sets ───────────────────────────────────────────────────────
# Features with NO planetary data (Arm 2)
HISTORY_FEATURES = [
    "event_class","geography","horizon_days",
    "days_since_last_event","recent_event_count_30d",
    "recent_event_count_90d","recent_event_count_365d",
    "historical_frequency_global","month_of_year",
    "year","month","quarter","day_of_year",
]
HISTORY_FEATURES = [c for c in HISTORY_FEATURES if c in df.columns]

# Features WITH planetary data (Arm 3)
PLANET_FEATURES = PLANET_SIGNS + [
    "Sun_retrograde","Moon_retrograde","Mercury_retrograde",
    "Venus_retrograde","Mars_retrograde","Jupiter_retrograde",
    "Saturn_retrograde","Rahu_retrograde","Ketu_retrograde",
    "count_conjunction","count_sextile","count_square",
    "count_trine","count_opposition",
] + ASPECT_COL
PLANET_FEATURES = [c for c in PLANET_FEATURES if c in df.columns]

ALL_FEATURES = HISTORY_FEATURES + PLANET_FEATURES

TARGET = "actual_outcome"

# ── Time-based train/test split ───────────────────────────────────────────────
SPLIT_YEAR = 2015   # train on pre-2015, test on 2015+
train = df[df["year"] < SPLIT_YEAR].copy()
test  = df[df["year"] >= SPLIT_YEAR].copy()

print(f"Train: {len(train):,} rows ({train['year'].min()}-{train['year'].max()})")
print(f"Test : {len(test):,} rows ({test['year'].min()}-{test['year'].max()})")
print(f"Target balance -- train pos rate: {train[TARGET].mean():.3f} | "
      f"test pos rate: {test[TARGET].mean():.3f}")

# ── Save ──────────────────────────────────────────────────────────────────────
df.to_csv(OUT_DIR / "events_clean.csv", index=False)
train.to_csv(OUT_DIR / "train.csv", index=False)
test.to_csv(OUT_DIR / "test.csv", index=False)

meta = {
    "total_rows": len(df),
    "train_rows": len(train),
    "test_rows":  len(test),
    "split_year": SPLIT_YEAR,
    "target": TARGET,
    "history_features": HISTORY_FEATURES,
    "planet_features": PLANET_FEATURES,
    "all_features": ALL_FEATURES,
    "pos_rate_train": float(train[TARGET].mean()),
    "pos_rate_test":  float(test[TARGET].mean()),
}
with open(OUT_DIR / "meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print("\nPhase 0 complete. Saved:")
print(f"   {OUT_DIR}/events_clean.csv")
print(f"   {OUT_DIR}/train.csv")
print(f"   {OUT_DIR}/test.csv")
print(f"   {OUT_DIR}/meta.json")
print(f"\nHistory features ({len(HISTORY_FEATURES)}): {HISTORY_FEATURES}")
print(f"Planet features  ({len(PLANET_FEATURES)}): {PLANET_FEATURES}")
