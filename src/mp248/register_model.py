import mlflow
from mlflow.tracking import MlflowClient
from src.mp248 import load_params

params = load_params()

# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Registered model name
model_name = params["training"]["registered_model_name"]

# URI of the selected trained model
model_uri = "models:/m-96d61b77e2d5463d868192b59add5f39"

# Register the model
registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=model_name
)

# Create MLflow client
client = MlflowClient()

# Assign champion alias
client.set_registered_model_alias(
    model_name,
    "champion",
    registered_model.version
)

print("MODEL REGISTERED SUCCESSFULLY")
print("Model Name:", model_name)
print("Version:", registered_model.version)
print("Alias: champion")
