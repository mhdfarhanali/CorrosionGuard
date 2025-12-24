import cv2
import numpy as np
from ultralytics import YOLO
import joblib
import torch
from .utils.helpers import extract_corrosion_area

YOLO_MODEL = "models/best.pt"
ML_MODEL = "models/severity_best.pkl"
SCALER = "models/scaler.pkl"

yolo = YOLO(YOLO_MODEL)
clf = joblib.load(ML_MODEL)
scaler = joblib.load(SCALER)

def predict_image(image_path):
    # YOLO inference
    result = yolo(image_path)[0]

    # extract area %
    corrosion_area = extract_corrosion_area(result)

    # build feature row
    sample = np.array([[corrosion_area, 0, 0, 0, 0, 25, 60, 1, 0]]) 
    sample_scaled = scaler.transform(sample)

    # severity prediction
    severity_id = clf.predict(sample_scaled)[0]
    severity_label = {0: "berat", 1: "sedang", 2: "fatal"}.get(severity_id, "unknown")

    # remaining life estimation (rule-based simple)
    remaining_life = max(0.5, 20 - (corrosion_area * 0.3))

    return {
        "corrosion_area_percent": float(corrosion_area),
        "severity": severity_label,
        "remaining_life_years": float(remaining_life),
        "recommendation": _generate_recommendation(severity_label)
    }

def _generate_recommendation(severity):
    if severity == "fatal":
        return "Segera lakukan replacement!"
    elif severity == "berat":
        return "Perbaikan dalam ≤ 3 bulan."
    return "Monitoring rutin."
