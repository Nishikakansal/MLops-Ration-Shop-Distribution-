
import hashlib
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.mp248 import load_params


ROOT = Path(__file__).resolve().parents[2]
params = load_params()


# 1. Load dataset

raw_path = ROOT / params["paths"]["raw_train"]
clean_path = ROOT / params["paths"]["clean_train"]

df = pd.read_csv(clean_path)

features = params["data"]["feature_cols"]
target = params["data"]["target_col"]

numeric_cols = params["data"]["numeric_cols"]
categorical_cols = params["data"]["categorical_cols"]

X = df[features]
y = df[target]


# 2. Calculate original dataset SHA-256

data_hash = hashlib.sha256(
    raw_path.read_bytes()
).hexdigest()


# 3. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["training"]["test_size"],
    random_state=params["training"]["random_state"]
)


# 4. Preprocessing

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])


# 5. Linear Regression configurations

models = {
    "Linear_Default": LinearRegression(),

    "Linear_No_Intercept": LinearRegression(
        fit_intercept=False
    ),

    "Linear_Positive": LinearRegression(
        positive=True
    )
}


# 6. MLflow setup

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment(
    params["training"]["experiment_name"]
)


# 7. Train and compare models

for name, estimator in models.items():

    pipeline = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("regressor", estimator)
    ])

    with mlflow.start_run(run_name=name) as run:

        # Train the model

        pipeline.fit(X_train, y_train)

        # Generate predictions

        predictions = pipeline.predict(X_test)

        # Calculate MAE

        mae = mean_absolute_error(y_test, predictions)

        # Log model parameters

        mlflow.log_param("model_type", name)
        mlflow.log_param("data_sha256", data_hash)
        mlflow.log_params(estimator.get_params())

        mlflow.log_param(
            "split_random_state",
            params["training"]["random_state"]
        )

        mlflow.log_param(
            "test_size",
            params["training"]["test_size"]
        )

        # Log evaluation metric

        mlflow.log_metric("validation_mae", mae)

        # Prepare input example

        input_example = X_test.head(5).copy()

        input_example = input_example.astype({
            col: "float64" for col in numeric_cols
        })

        # Log trained model in MLflow

        model_info = mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="model",
            input_example=input_example,
            serialization_format="cloudpickle"
        )

        # Display experiment results

        print("\nMODEL TRAINING COMPLETED")
        print("-------------------------")
        print("Model:", name)
        print("MAE:", round(mae, 4))
        print("Run ID:", run.info.run_id)
        print("Model URI:", model_info.model_uri)


# 8. Display training summary

print("\nALL THREE EXPERIMENTS COMPLETED")
print("-------------------------------")
print("Dataset shape:", df.shape)
print("Data SHA-256:", data_hash)
print("Training rows:", len(X_train))
print("Validation rows:", len(X_test))
