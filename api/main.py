from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import numpy as np
import tempfile
import cv2
import uvicorn
import joblib
from ultralytics import YOLO
from pydantic import BaseModel
from typing import Optional
import pandas as pd
import os
import re

from src.utils.helpers import extract_corrosion_area

# Model Paths

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "models"))

YOLO_PATH = os.path.join(MODEL_DIR, "best_1.pt")
ML_MODEL_PATH = os.path.join(MODEL_DIR, "severity_best.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

# Load YOLO

yolo_model = YOLO(YOLO_PATH)

severity_model = joblib.load(ML_MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

severity_label_map = {0: "berat", 1: "sedang", 2: "fatal"}

# FastAPI App

app = FastAPI(
    title="CorrosionGuard API",
    description="Corrosion segmentation + severity prediction",
    version="7.0.0"
)

# Output directory

OUTPUT_DIR = os.path.join(BASE_DIR, "..", "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")

# Remaining Life Function

def estimate_remaining_life(area_percent: float, corrosion_rate: float = 0.5):
    base_life = 20
    reduction = area_percent * corrosion_rate * 0.1
    return max(0.3, base_life - reduction)

# Response Schema

class PredictionResponse(BaseModel):
    corrosion_area_percent: float
    severity: str
    remaining_life_years: float
    recommendation: str
    segmented_image_path: Optional[str] = None

# Clean Filename

def clean_filename(filename: str) -> str:
    filename = filename.replace(" ", "_")
    filename = re.sub(r"[^A-Za-z0-9._-]", "", filename)
    return filename

# Predict Endpoint
@app.post("/predict", response_model=PredictionResponse)
async def predict_corrosion(file: UploadFile = File(...)):

    try:
        # Save uploaded image
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
        temp_file.write(await file.read())
        temp_path = temp_file.name

        # Segemnetation
        results = yolo_model.predict(
            source=temp_path,
            imgsz=640,
            conf=0.25,
            task="segment",
            verbose=False
        )

        yolo_out = results[0]

        corrosion_area_percent = extract_corrosion_area(yolo_out)

        # Remaining life
        remaining_life = round(estimate_remaining_life(corrosion_area_percent), 2)

        # ML features
        feature_row = {
            "corrosion_area_percent": corrosion_area_percent,
            "pit_depth_mm": 2.0,
            "wall_thickness_mm": 8.0,
            "min_allowable_thickness_mm": 6.0,
            "corrosion_rate_mm_per_year": 0.3,
            "temperature_C": 40,
            "humidity_percent": 70,
            "environment": 1,
            "remaining_life_years": remaining_life,
        }

        df = pd.DataFrame([feature_row])
        scaled = scaler.transform(df)

        severity_id = severity_model.predict(scaled)[0]
        severity = severity_label_map.get(severity_id, "unknown")

        if severity == "fatal":
            reco = "Segera lakukan replacement!"
        elif severity == "berat":
            reco = "Jadwalkan corrective maintenance dalam ≤ 3 bulan."
        elif severity == "sedang":
            reco = "Lakukan monitoring rutin dan inspeksi lanjutan."
        else:
            reco = "Data tidak cukup."

        # Save segmented image
        safe_name = clean_filename(file.filename)
        output_filename = f"seg_{safe_name}"
        save_path = os.path.join(OUTPUT_DIR, output_filename)
        output_url = f"/outputs/{output_filename}"

        try:
            seg_img = yolo_out.plot()
            cv2.imwrite(save_path, seg_img)
        except:
            output_url = None

        return PredictionResponse(
            corrosion_area_percent=corrosion_area_percent,
            severity=severity,
            remaining_life_years=remaining_life,
            recommendation=reco,
            segmented_image_path=output_url
        )

    except Exception as e:
        print("ERROR:", e)
        return JSONResponse(status_code=500, content={"error": f"Server Error: {str(e)}"})


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000)