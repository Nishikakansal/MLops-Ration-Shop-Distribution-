import pandas as pd
from src.mp248 import load_params
from src.mp248.checks import (
    find_duplicate_rows,
    find_sentinel_values,
    find_target_typos,
    find_unit_mixup,
)
from src.mp248.clean import clean_train_data


def _sample_raw_df():
    return pd.DataFrame(
        [
            {
                "record_id": "R1",
                "date": "2026-01-01",
                "cards_attached": 500,
                "working_hours": 6.0,
                "biometric_failures": 10,
                "temp_c": 25.0,
                "stock_kg_morning": 1000,
                "days_to_month_end": 10,
                "shop_area": "urban",
                "block": "Block North",
                "kg_entered_in_epos_at_close": 800.0,
                "grain_kg": 805.0,
            },
            {
                "record_id": "R2",
                "date": "2026-01-02",
                "cards_attached": 600,
                "working_hours": 360.0,
                "biometric_failures": -1,
                "temp_c": 26.0,
                "stock_kg_morning": 1200,
                "days_to_month_end": 9,
                "shop_area": "rural",
                "block": "Block South",
                "kg_entered_in_epos_at_close": 900.0,
                "grain_kg": 9050.0,
            },
            {
                "record_id": "R3",
                "date": "2026-03-15",
                "cards_attached": 980,
                "working_hours": 7.0,
                "biometric_failures": 20,
                "temp_c": 27.0,
                "stock_kg_morning": 1100,
                "days_to_month_end": 16,
                "shop_area": "tribal",
                "block": "Block East",
                "kg_entered_in_epos_at_close": 700.0,
                "grain_kg": 705.0,
            },
        ]
    )


def test_checks_detect_issues():
    df = _sample_raw_df()
    assert find_duplicate_rows(df) == 0
    sentinels = find_sentinel_values(df, ["biometric_failures", "working_hours"])
    assert sentinels == [("biometric_failures", -1, 1)]
    mixups = find_unit_mixup(df, ["working_hours"])
    assert len(mixups) == 1 and mixups[0][0] == "working_hours" and mixups[0][1] == "Block South"
    count, _, _, _ = find_target_typos(df)
    assert count == 1


def test_clean_train_data_fixes_all_issues():
    params = load_params("params.yaml")
    df = _sample_raw_df()
    cleaned = clean_train_data(df, params)

    assert "kg_entered_in_epos_at_close" not in cleaned.columns
    assert len(cleaned) == 2
    assert cleaned.loc[cleaned["block"] == "Block South", "working_hours"].iloc[0] == 6.0
    assert (cleaned["biometric_failures"] >= 0).all()
    assert cleaned["grain_kg"].max() < 2000.0
