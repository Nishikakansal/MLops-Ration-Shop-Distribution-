import pandas as pd
from src.mp248 import load_params


def find_leaking_column(train_df, holdout_df, target_col="grain_kg"):
    extra_cols = [c for c in train_df.columns if c not in holdout_df.columns and c != target_col]
    results = []
    for col in extra_cols:
        corr = train_df[col].corr(train_df[target_col], method="spearman")
        results.append((col, round(float(corr), 4)))
    return results


def find_unit_mixup(train_df, numeric_cols, group_col="block"):
    findings = []
    for col in numeric_cols:
        means = train_df.groupby(group_col)[col].mean()
        min_mean = means.min()
        max_mean = means.max()
        if min_mean > 0 and max_mean / min_mean >= 8:
            affected_group = means.idxmax()
            other_mean = means.drop(affected_group).mean()
            ratio = round(float(max_mean / other_mean), 2)
            findings.append((col, affected_group, ratio))
    return findings


def find_sentinel_values(train_df, numeric_cols):
    findings = []
    for col in numeric_cols:
        neg = train_df[train_df[col] < 0][col]
        if len(neg) > 0:
            val = neg.value_counts().idxmax()
            cnt = int((train_df[col] == val).sum())
            findings.append((col, int(val) if float(val).is_integer() else float(val), cnt))
    return findings


def find_duplicate_rows(train_df):
    return int(train_df.duplicated().sum())


def find_stuck_sensor(train_df, numeric_cols, date_col="date", min_run=10):
    df = train_df.sort_values([date_col, "record_id"]).reset_index(drop=True)
    findings = []
    for col in numeric_cols:
        s = df[col]
        run_ids = (s != s.shift()).cumsum()
        runs = df.groupby(run_ids).agg(
            value=(col, "first"),
            length=(col, "count"),
            start_date=(date_col, "min"),
            end_date=(date_col, "max"),
        )
        long_runs = runs[runs["length"] >= min_run]
        for _, row in long_runs.iterrows():
            findings.append((col, row["value"], int(row["length"]), row["start_date"], row["end_date"]))
    return findings


def find_target_typos(train_df, target_col="grain_kg"):
    sorted_vals = train_df[target_col].sort_values(ascending=False).values
    for i in range(len(sorted_vals) - 1):
        if sorted_vals[i] / sorted_vals[i + 1] > 4.0:
            cutoff = float((sorted_vals[i] + sorted_vals[i + 1]) / 2)
            count = int((train_df[target_col] > cutoff).sum())
            return count, cutoff, float(sorted_vals[i]), float(sorted_vals[i + 1])
    return 0, None, None, None


def find_spelling_variants(train_df, later_df, cat_cols):
    results = {}
    for col in cat_cols:
        train_vals = sorted(train_df[col].unique().tolist())
        later_vals = sorted(later_df[col].unique().tolist())
        results[col] = {
            "train_unique": train_vals,
            "later_unique": later_vals,
            "has_variants": train_vals != later_vals,
        }
    return results


def run_all_checks(params_path="params.yaml"):
    params = load_params(params_path)
    train_df = pd.read_csv(params["paths"]["raw_train"])
    later_df = pd.read_csv(params["paths"]["raw_later"])
    holdout_df = pd.read_csv(params["paths"]["holdout"])

    num_cols = params["data"]["numeric_cols"]
    cat_cols = params["data"]["categorical_cols"]
    target_col = params["data"]["target_col"]

    print("=== 1. Leaking Column ===")
    leaks = find_leaking_column(train_df, holdout_df, target_col)
    print("Found:", leaks)

    print("\n=== 2. Unit Mixup ===")
    mixups = find_unit_mixup(train_df, num_cols)
    print("Found:", mixups)

    print("\n=== 3. Sentinel Value ===")
    sentinels = find_sentinel_values(train_df, num_cols)
    print("Found:", sentinels)

    print("\n=== 4. Duplicate Rows ===")
    dups = find_duplicate_rows(train_df)
    print("Extra duplicate rows:", dups)

    print("\n=== 5. Stuck Sensor ===")
    stuck = find_stuck_sensor(train_df, num_cols)
    print("Found:", stuck)

    print("\n=== 6. Target Typos ===")
    typo_count, cutoff, low_typo, high_normal = find_target_typos(train_df, target_col)
    print(f"Count: {typo_count}, min typo: {low_typo}, max normal: {high_normal}")

    print("\n=== 7. Spelling Variants ===")
    variants = find_spelling_variants(train_df, later_df, cat_cols)
    print("Results:", variants)


if __name__ == "__main__":
    run_all_checks()
