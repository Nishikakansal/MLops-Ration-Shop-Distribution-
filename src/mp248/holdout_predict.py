
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from src.mp248 import load_params




ROOT = Path(__file__).resolve().parents[2]
params = load_params()




mlflow.set_tracking_uri("sqlite:///mlflow.db")




model_name = params["training"]["registered_model_name"]

model_uri = f"models:/{model_name}@champion"

model = mlflow.sklearn.load_model(model_uri)




holdout_path = ROOT / params["paths"]["holdout"]

df = pd.read_csv(holdout_path)


# Select input features

features = params["data"]["feature_cols"]

X = df[features]


# Generate predictions

predictions = model.predict(X)


# Create predictions dataframe

result = pd.DataFrame({
    "record_id": df[params["data"]["id_col"]],
    "prediction": predictions
})


# Create output directory

output_path = ROOT / params["paths"]["predictions_output"]

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)


# Save predictions

result.to_csv(output_path, index=False)




print("\nHOLDOUT PREDICTIONS COMPLETED")
print("-----------------------------")
print("Model Name:", model_name)
print("Model Alias: champion")
print("Total Predictions:", len(result))
print("Saved at:", output_path)

print("\nFirst five predictions:")
print(result.head())
