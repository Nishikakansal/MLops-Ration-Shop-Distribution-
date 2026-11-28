
from pathlib import Path

import mlflow
import mlflow.sklearn
import joblib

from src.mp248 import load_params


# Load configuration

ROOT = Path(__file__).resolve().parents[2]
params = load_params()


# Connect to MLflow database

mlflow.set_tracking_uri("sqlite:///mlflow.db")


# Get champion model URI

model_name = params["training"]["registered_model_name"]

model_uri = f"models:/{model_name}@champion"


# Load champion model

model = mlflow.sklearn.load_model(model_uri)


# Set output path

model_path = ROOT / params["paths"]["model_output"]


# Create models directory

model_path.parent.mkdir(
    parents=True,
    exist_ok=True
)


# Save trained model

joblib.dump(model, model_path)


print("MODEL EXPORTED SUCCESSFULLY")
print("Model Name:", model_name)
print("Alias: champion")
print("Saved at:", model_path)
