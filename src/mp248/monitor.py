import hashlib
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.mp248 import load_params


def calc_psi(base, curr, bins=10):
    breaks = np.percentile(base, np.linspace(0, 100, bins + 1))
    breaks[0], breaks[-1] = -np.inf, np.inf
    b_pct = np.clip(np.histogram(base, bins=breaks)[0] / len(base), 1e-6, None)
    c_pct = np.clip(np.histogram(curr, bins=breaks)[0] / len(curr), 1e-6, None)
    return round(float(np.sum((c_pct - b_pct) * np.log(c_pct / b_pct))), 4)


params = load_params()
train_df = pd.read_csv(params["paths"]["clean_train"])
later_df = pd.read_csv(params["paths"]["raw_later"])

bins = params["monitoring"]["psi_bins"]
num_cols = params["data"]["numeric_cols"]
cat_cols = params["data"]["categorical_cols"]
features = params["data"]["feature_cols"]
target = params["data"]["target_col"]
date_col = params["data"]["date_col"]

psi_scores = {col: calc_psi(train_df[col].values, later_df[col].values, bins) for col in num_cols}
most_drifted = max(psi_scores, key=psi_scores.get)
print("PSI:", psi_scores)
print("Most drifted:", most_drifted)

v1 = joblib.load(params["paths"]["model_output"])
group_mae = {}
for block_name in ["Block North", "Block South", "Block East"]:
    sub = later_df[later_df["block"] == block_name]
    group_mae[block_name] = round(float(mean_absolute_error(sub[target], v1.predict(sub[features]))), 4)

worst_group = max(group_mae, key=group_mae.get)
print("MAE by block:", group_mae)
print("Worst served group:", worst_group)

later_sorted = later_df.sort_values(date_col).reset_index(drop=True)
split_idx = int(len(later_sorted) * params["monitoring"]["later_train_ratio"])
later_train = later_sorted.iloc[:split_idx]
later_check = later_sorted.iloc[split_idx:]

retrain_df = pd.concat([train_df[features + [target]], later_train[features + [target]]], ignore_index=True)

pre = ColumnTransformer([
    ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
    ("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),
])
v2 = Pipeline([("preprocessor", pre), ("regressor", LinearRegression())])
v2.fit(retrain_df[features], retrain_df[target])

mae_v1 = round(float(mean_absolute_error(later_check[target], v1.predict(later_check[features]))), 4)
mae_v2 = round(float(mean_absolute_error(later_check[target], v2.predict(later_check[features]))), 4)
min_imp = params["monitoring"]["promotion_min_improvement"]
decision = "promote" if mae_v2 <= mae_v1 * (1 - min_imp) else "keep"

data_hash = hashlib.sha256(Path(params["paths"]["raw_train"]).read_bytes()).hexdigest()
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment(params["training"]["experiment_name"])
model_name = params["training"]["registered_model_name"]

with mlflow.start_run(run_name="Linear_Retrain_v2"):
    mlflow.log_param("model_type", "Linear_Retrain_v2")
    mlflow.log_param("data_sha256", data_hash)
    mlflow.log_metric("mae_v1_on_check", mae_v1)
    mlflow.log_metric("mae_v2_on_check", mae_v2)
    info = mlflow.sklearn.log_model(
        sk_model=v2,
        name="model",
        serialization_format="cloudpickle",
        registered_model_name=model_name,
    )

v2_version = info.registered_model_version
if decision == "promote":
    MlflowClient().set_registered_model_alias(model_name, "champion", v2_version)
    joblib.dump(v2, params["paths"]["model_output"])

print(f"v1 check MAE: {mae_v1}, v2 check MAE: {mae_v2}, decision: {decision}, v2 version: {v2_version}")
