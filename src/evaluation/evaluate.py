from ultralytics import YOLO
import os

MODEL_PATH = "models/best.pt"

def evaluate():
    print("Evaluating YOLOv8 model...")

    assert os.path.exists(MODEL_PATH), "Model not found!"

    model = YOLO(MODEL_PATH)
    metrics = model.val()

    print("\nEvaluation Metrics:")
    print(metrics)
    return metrics


if __name__ == "__main__":
    evaluate()