from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "test" / "images"
LABEL_DIR = ROOT / "test" / "labels"
IMAGES = sorted(path for path in IMAGE_DIR.iterdir() if path.is_file())
WEIGHTS = ROOT / "runs" / "detect" / "outputs" / "yolo" / "sackbag-v1" / "weights" / "best.pt"


def truth_count(image_path: Path) -> int:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()) if label_path.exists() else 0


def clahe(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    return cv2.cvtColor(cv2.merge((lightness, a, b)), cv2.COLOR_LAB2BGR)


def main() -> None:
    model = YOLO(str(WEIGHTS))
    truth = {path.name: truth_count(path) for path in IMAGES}
    print("method MAE exact_match undercount overcount dense_MAE")
    cases = (
        ("raw-640", lambda image: image, 640),
        ("clahe-640", clahe, 640),
        ("raw-960", lambda image: image, 960),
        ("clahe-960", clahe, 960),
    )
    for name, transform, image_size in cases:
        sources = []
        for path in IMAGES:
            image = cv2.imread(str(path))
            sources.append(transform(image))
        predictions = model.predict(sources, conf=0.25, imgsz=image_size, iou=0.70, device="cpu", stream=True, verbose=False)
        errors, dense_errors = [], []
        exact = under = over = 0
        for path, prediction in zip(IMAGES, predictions):
            target = truth[path.name]
            delta = len(prediction.boxes) - target
            errors.append(abs(delta))
            exact += int(delta == 0)
            under += int(delta < 0)
            over += int(delta > 0)
            if target >= 5:
                dense_errors.append(abs(delta))
        print(f"{name} {mean(errors):.3f} {exact}/{len(IMAGES)} {under} {over} {mean(dense_errors):.3f}", flush=True)


if __name__ == "__main__":
    main()
