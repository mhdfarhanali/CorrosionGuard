import os
from ultralytics import YOLO

YAML_PATH = "data/rust.yaml"
SAVE_DIR = "models/"

def train_model():
    print("Starting YOLOv8 segmentation training...")
    assert os.path.exists(YAML_PATH), "YAML dataset not found!"

    model = YOLO("yolov8s-seg.pt")

    results = model.train(
        data=YAML_PATH,
        epochs=50,
        imgsz=640,
        batch=4,
        lr0=0.001,
        patience=10,
        device="mps"
    )

    # Save copies to /models
    best_path = "runs/segment/train/weights/best.pt"
    last_path = "runs/segment/train/weights/last.pt"

    os.makedirs(SAVE_DIR, exist_ok=True)
    if os.path.exists(best_path):
        os.system(f"cp {best_path} {SAVE_DIR}/best.pt")
    if os.path.exists(last_path):
        os.system(f"cp {last_path} {SAVE_DIR}/last.pt")

    print("Training selesai. Model disimpan di folder /models")
    return results


if __name__ == "__main__":
    train_model()