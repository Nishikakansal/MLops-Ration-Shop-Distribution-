
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
        }

        if hasattr(record, "event_data"):
            log_record.update(record.event_data)

        return json.dumps(log_record)


logger = logging.getLogger("ration_api")
logger.setLevel(logging.INFO)

handler = logging.StreamHandler()
handler.setFormatter(JSONFormatter())

logger.addHandler(handler)


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"

model = joblib.load(MODEL_PATH)



app = FastAPI(title="MP248 Ration Shop Prediction API")



FEATURE_COLS = [
    "cards_attached",
    "working_hours",
    "biometric_failures",
    "temp_c",
    "stock_kg_morning",
    "days_to_month_end",
    "shop_area",
    "block",
]


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cards_attached: int = Field(..., ge=100)
    working_hours: float
    biometric_failures: int
    temp_c: float = Field(..., le=75.0)
    stock_kg_morning: int
    days_to_month_end: int
    shop_area: str
    block: str



class PredictResponse(BaseModel):
    prediction: float


class HealthResponse(BaseModel):
    status: str



@app.get("/health", response_model=HealthResponse)
def health():
    return {"status": "ok"}



@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):

    row = req.model_dump()

    df = pd.DataFrame([row])[FEATURE_COLS]

    pred = float(model.predict(df)[0])

    logger.info(
        "prediction_made",
        extra={
            "event_data": {
                "cards_attached": req.cards_attached,
                "block": req.block,
                "prediction": round(pred, 1),
            }
        },
    )

    return {"prediction": round(pred, 1)}
