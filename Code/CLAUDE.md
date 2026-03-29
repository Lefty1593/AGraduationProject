# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview
- Purpose: simulate shared-bike telemetry/maintenance data, then clean and extract features for predictive maintenance/fault modeling.
- Key assets:
  - `data_generator.py`: CLI to generate synthetic datasets (clean or noisy raw) across unlock logs, GPS traces, battery curves, IMU bursts, user reports, fault history, and maintenance records.
  - `scripts/clean_and_features.py`: sample cleaning + feature engineering pipeline that ingests raw CSVs, cleans anomalies, aggregates features, and produces parquet splits.
  - `meta/feature_dict.json`: field/column descriptions for raw and cleaned CSVs.
  - Generated data under `data/` (top-level legacy clean set), `data/clean/` (clean set), and `data/raw/` (noisy raw set).

## Setup & dependencies
- Python (>=3.9 recommended). Install basics:
  ```bash
  pip install pandas numpy scipy
  ```
  (Add scikit-learn/joblib/Flask/etc. only if you extend into modeling/service layers.)

## Common commands
- Generate data (raw noisy):
  ```bash
  python data_generator.py --mode raw --output data --vehicles 20 --days 14 --seed 42
  ```
- Generate clean data only (no noise):
  ```bash
  python data_generator.py --mode clean --output data
  ```
- Generate both raw and clean (separate subdirs):
  ```bash
  python data_generator.py --mode both --output data
  ```
- Run cleaning + feature pipeline (expects `data/raw/*.csv`, writes parquet to `data/processed/`):
  ```bash
  python scripts/clean_and_features.py --raw data/raw --out data/processed
  ```
- Verify outputs (example): `ls data/processed/` to see `feature_table.parquet`, `train.parquet`, `val.parquet`, `test.parquet`.

## Data & feature pipeline notes
- Raw anomalies injected (per generator): missing values, duplicates, out-of-order timestamps, cross-vehicle unlock noise, voltage unit spikes, SOC overshoot, GPS drift, IMU spikes/missing.
- Cleaning highlights (`scripts/clean_and_features.py`):
  - Battery: drop missing timestamps/IDs, cap absurd voltage/SOC, per-vehicle interpolation/ffill/bfill, drop remaining NaNs.
  - GPS/unlock: drop missing IDs/timestamps, deduplicate, sort by vehicle+timestamp.
  - IMU: resample per vehicle into 10s windows; compute ax mean/std/RMS and simple periodogram peak freq.
  - Aggregation: per-vehicle stats (SOC mean/std/min/max, low-SOC count; GPS “stuck” ratio; unlock success rate; user report/fault counts; IMU aggregated stats). Produces `feature_table.parquet` plus train/val/test split (random shuffle 70/15/15).

## File layout (essentials)
- `data_generator.py` — synthetic data CLI; produces `data/clean/*.csv` and/or `data/raw/*.csv` depending on mode.
- `scripts/clean_and_features.py` — cleaning + feature engineering to parquet splits.
- `meta/feature_dict.json` — column meanings for raw/clean outputs.
- `data/` — generated artifacts (may contain legacy top-level clean CSVs; prefer `data/raw` and `data/clean`).

## Conventions / tips
- Prefer `data/raw` as input for cleaning; treat top-level CSVs as older clean outputs.
- Update dependencies minimally; no tests or lint config are present yet.
- Keep outputs under `data/processed` when running feature pipeline.
