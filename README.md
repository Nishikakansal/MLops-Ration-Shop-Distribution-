# MP248 — Ration Shop Distribution (Guwahati)

- **Group ID:** G101
- **Problem ID:** MP248
- **Course:** SCSE3040 MLOps

## Team Members

| Enrolment No. | Name |
|---|---|
| S24CSEU2198 | ronitjaiswal |
| S24CSEU2196 | SatyamGupta |
| S24CSEU2206 | AayushiRaj |
| S24CSEU2194 | ParthSarthi |
| S24CSEU2205 | Nishika |

## Project Structure

- `data/raw/` — DVC-tracked raw data (`train.csv.dvc`, `later.csv.dvc`) and `holdout_features.csv`
- `data/processed/` — cleaned training data (`train_clean.csv`)
- `src/mp248/` — data quality checks, preprocessing, and pipeline modules
- `reports/findings.yaml` — recorded data audit, tracking, and monitoring answers
- `params.yaml` — shared pipeline paths and parameters
- `tests/` — pytest unit and API tests

## Running Data Checks & Preprocessing

```bash
python -m src.mp248.checks
python -m src.mp248.clean
pytest
```
