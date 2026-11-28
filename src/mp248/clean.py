from pathlib import Path
import pandas as pd
from src.mp248 import load_params


def clean_train_data(df, params):
    clean = df.copy()
    clean_cfg = params["cleaning"]
    data_cfg = params["data"]

    leak_col = data_cfg["leaking_col"]
    if leak_col in clean.columns:
        clean = clean.drop(columns=[leak_col])

    group_col = clean_cfg["unit_mixup_group_col"]
    group_val = clean_cfg["unit_mixup_group_value"]
    mix_col = clean_cfg["unit_mixup_col"]
    mix_factor = clean_cfg["unit_mixup_factor"]
    clean.loc[clean[group_col] == group_val, mix_col] = (
        clean.loc[clean[group_col] == group_val, mix_col] / mix_factor
    )

    sent_col = clean_cfg["sentinel_col"]
    sent_val = clean_cfg["sentinel_value"]
    valid_median = clean.loc[clean[sent_col] != sent_val, sent_col].median()
    clean.loc[clean[sent_col] == sent_val, sent_col] = valid_median

    date_col = data_cfg["date_col"]
    stuck_mask = (clean[date_col] >= clean_cfg["stuck_sensor_start"]) & (
        clean[date_col] <= clean_cfg["stuck_sensor_end"]
    )
    clean = clean[~stuck_mask].reset_index(drop=True)

    target_col = data_cfg["target_col"]
    if target_col in clean.columns:
        typo_mask = clean[target_col] > clean_cfg["target_typo_threshold"]
        clean.loc[typo_mask, target_col] = (
            clean.loc[typo_mask, target_col] / clean_cfg["target_typo_factor"]
        )

    return clean


def main(params_path="params.yaml"):
    params = load_params(params_path)
    raw_df = pd.read_csv(params["paths"]["raw_train"])
    clean_df = clean_train_data(raw_df, params)

    out_path = Path(params["paths"]["clean_train"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(out_path, index=False)

    print(f"Raw rows: {len(raw_df)}, Raw cols: {raw_df.shape[1]}")
    print(f"Clean rows: {len(clean_df)}, Clean cols: {clean_df.shape[1]}")
    print(f"Saved cleaned training data to {out_path}")


if __name__ == "__main__":
    main()
