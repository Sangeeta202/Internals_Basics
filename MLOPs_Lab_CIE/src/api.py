from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import numpy as np
import json
from datetime import datetime

app = FastAPI()

# Load model
model = joblib.load("models/best_model.pkl")

# Input schema
class InputData(BaseModel):
    track_count: int = Field(..., ge=2, le=64)
    sample_rate_khz: float = Field(..., ge=22, le=400)
    dynamic_range_db: float = Field(..., ge=6, le=25)
    is_mastered: int = Field(..., ge=0, le=1)

# Health check
@app.get("/status")
def status():
    return {"status": "healthy", "model_loaded": True}

# Prediction endpoint
@app.post("/predict")
def predict(data: InputData):
    features = np.array([[ 
        data.track_count,
        data.sample_rate_khz,
        data.dynamic_range_db,
        data.is_mastered
    ]])

    prediction = model.predict(features)[0]

    # ✅ Logging (Task 4 requirement)
    log = {
        "timestamp": str(datetime.now()),
        "input": data.dict(),
        "prediction": float(prediction)
    }

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")

    return {"prediction": float(prediction)}