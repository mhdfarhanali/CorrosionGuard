import os
import glob
import yaml
import cv2
import numpy as np
from pathlib import Path

DATA_PATH = "data/raw/corrosion_dataset"
YAML_PATH = "data/rust.yaml"


def fix_empty_and_invalid_labels():
    """Hapus label kosong & invalid + gambar terkait."""
    for split in ["train", "valid", "test"]:
        label_files = glob.glob(f"{DATA_PATH}/{split}/labels/*.txt")

        for txt in label_files:
            with open(txt, "r") as f:
                lines = [L.strip() for L in f.readlines()]

            # Hapus label kosong
            if len(lines) == 0 or (len(lines) == 1 and lines[0] == ""):
                _remove_file(txt)
                continue

            # Cek format YOLO minimal: class + 2 koordinat
            valid_lines = []
            for L in lines:
                parts = L.split()
                if len(parts) < 3:
                    _remove_file(txt)
                    break
                parts[0] = "0"  # normalisasi class → corrosion
                valid_lines.append(" ".join(parts))

            if len(valid_lines) > 0:
                with open(txt, "w") as f:
                    f.write("\n".join(valid_lines))


def _remove_file(label_path):
    """Hapus file label & image pasangannya."""
    print("Removing invalid:", label_path)
    os.remove(label_path)

    img_jpg = label_path.replace("labels", "images").replace(".txt", ".jpg")
    img_png = label_path.replace("labels", "images").replace(".txt", ".png")

    if os.path.exists(img_jpg):
        os.remove(img_jpg)
    if os.path.exists(img_png):
        os.remove(img_png)


def generate_yaml():
    yaml_data = {
        "path": "data/raw/corrosion_dataset",
        "train": "train",
        "val": "valid",
        "test": "test",
        "names": {0: "corrosion"}
    }

    with open(YAML_PATH, "w") as f:
        yaml.dump(yaml_data, f)

    print("Generated YAML:", YAML_PATH)


def summarize_dataset():
    train_count = len(glob.glob(f"{DATA_PATH}/train/images/*"))
    val_count = len(glob.glob(f"{DATA_PATH}/valid/images/*"))
    test_count = len(glob.glob(f"{DATA_PATH}/test/images/*"))

    summary = {
        "train": train_count,
        "valid": val_count,
        "test": test_count,
        "total": train_count + val_count + test_count,
        "class": "corrosion"
    }

    print("\nDataset Summary")
    print(summary)
    return summary


def run_preprocessing():
    print("Running dataset preparation...")
    fix_empty_and_invalid_labels()
    generate_yaml()
    summarize_dataset()
    print("Dataset ready!")


if __name__ == "__main__":
    run_preprocessing()