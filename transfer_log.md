# Data Handoff / Transfer Log (G101 - MP248)

Hey, data preprocessing part is done. Writing this quick note so you can start the model training part directly.

## Data files
- `data/raw/train.csv` - 1000 rows, 12 cols (raw messy data, tracked with DVC, dont edit this file)
- `data/raw/later.csv` - 300 rows, 12 cols (Jul-Aug data for monitoring/retraining later, tracked with DVC)
- `data/raw/holdout_features.csv` - 250 rows, 10 cols (Sep data without target, for final prediction)
- `data/processed/train_clean.csv` - 909 rows, 11 cols (use this for training v1)

If `data/processed/train_clean.csv` isn't there after pulling, just run:
`python -m src.mp248.clean`

## First 5 rows (cleaned train data)
```
record_id,date,cards_attached,working_hours,biometric_failures,temp_c,stock_kg_morning,days_to_month_end,shop_area,block,grain_kg
R00001,2026-01-01,1974,6.9,54,23.2,2085,19,urban,Block South,1425.5
R00002,2026-01-01,227,6.7,68,29.7,418,17,urban,Block North,630.1
R00003,2026-01-01,1933,4.5,55,30.8,2847,17,tribal,Block East,1077.7
R00004,2026-01-01,1684,9.5,9,22.5,348,27,rural,Block South,1404.2
R00005,2026-01-01,365,3.1,66,18.7,1721,8,rural,Block South,787.4
```

## Columns & Features
Use these 8 features for training (same ones are in `params.yaml` under `data.feature_cols`):
- `cards_attached` (int, ration cards at shop)
- `working_hours` (float, hours open)
- `biometric_failures` (int, failed fingerprint checks)
- `temp_c` (float, max temperature in C)
- `stock_kg_morning` (int, opening grain stock in kg)
- `days_to_month_end` (int, days left in month)
- `shop_area` (text: urban, rural, tribal)
- `block` (text: Block North, Block South, Block East)

Target:
- `grain_kg` (float, grain distributed in kg - regression with MAE)

Not used as features:
- `record_id`, `date` (just id and date)
- `kg_entered_in_epos_at_close` (removed because its data leakage, not in holdout or API)

## What's done so far
- Set up DVC (`dvc init` + tracked `train.csv` and `later.csv` in `data/raw/`)
- Checked all 7 data issues in `src/mp248/checks.py` and filled `data_issues` in `reports/findings.yaml`
- Cleaned the training data in `src/mp248/clean.py`:
  - dropped leaking column `kg_entered_in_epos_at_close`
  - fixed `working_hours` in `Block South` (was in minutes, divided by 60)
  - replaced `-1` in `biometric_failures` (46 rows) with median (38)
  - removed 91 stuck sensor rows (`2026-03-10` to `2026-03-24` where `cards_attached` was stuck at 980)
  - fixed 14 `grain_kg` target typos (> 5000 divided by 10)
  - no duplicate rows and no spelling issues were found
- Added `params.yaml`, `requirements.txt`, `README.md`, and basic tests in `tests/test_preprocessing.py`

## Quick notes for next step (Model Lead)
- Load settings from `params.yaml` using `load_params()` in `src/mp248/__init__.py`
- For MLflow, log `data_sha256` from `data/raw/train.csv`: `71fbb1e8e65e0d94385549d491bb2144c841f1d634048410f346704e7185e176`
- Also note: `later.csv` is already clean except it still has `kg_entered_in_epos_at_close`, so remember to select only the 8 features when testing on `later.csv`
- `temp_c` goes higher in `later.csv` (up to ~62 C vs ~46 C in train), so linear/ridge models generalize much better than plain tree models
