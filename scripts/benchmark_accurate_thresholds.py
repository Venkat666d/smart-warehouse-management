from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "sack_detection" / "accurate_model" / "detection_ready" / "val"
IMAGE_DIR = DATA_ROOT / "images"
LABEL_DIR = DATA_ROOT / "labels"
WEIGHTS = ROOT / "runs" / "detect" / "outputs" / "yolo" / "accurate-model-v1" / "weights" / "best.pt"
OUTPUT = ROOT / "runs" / "detect" / "outputs" / "yolo" / "accurate-model-v1" / "threshold_benchmark.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CONFIDENCES = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
NMS_IOUS = (0.30, 0.35, 0.40, 0.45, 0.55, 0.65, 0.70, 0.80)


def truth_count(image: Path) -> int:
    labels = LABEL_DIR / f"{image.stem}.txt"
    return sum(1 for row in labels.read_text(encoding="utf-8").splitlines() if row.strip()) if labels.exists() else 0


def nms_count(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> int:
    if len(boxes) == 0:
        return 0
    order = np.argsort(scores)[::-1]
    kept = 0
    while order.size:
        index = int(order[0])
        kept += 1
        rest = order[1:]
        if not rest.size:
            break
        left = np.maximum(boxes[index, 0], boxes[rest, 0])
        top = np.maximum(boxes[index, 1], boxes[rest, 1])
        right = np.minimum(boxes[index, 2], boxes[rest, 2])
        bottom = np.minimum(boxes[index, 3], boxes[rest, 3])
        intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
        area_a = np.maximum(0, boxes[index, 2] - boxes[index, 0]) * np.maximum(0, boxes[index, 3] - boxes[index, 1])
        area_b = np.maximum(0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0, boxes[rest, 3] - boxes[rest, 1])
        iou = intersection / (area_a + area_b - intersection + 1e-9)
        order = rest[iou <= threshold]
    return kept


def main() -> None:
    images = sorted(path for path in IMAGE_DIR.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images or not WEIGHTS.is_file():
        raise SystemExit(f"Missing validation images or trained checkpoint: {IMAGE_DIR}, {WEIGHTS}")
    truth = [truth_count(path) for path in images]
    model = YOLO(str(WEIGHTS))
    detections = []
    predictions = model.predict(
        source=[str(path) for path in images],
        conf=0.01,
        iou=0.99,
        imgsz=640,
        device="cpu",
        max_det=300,
        stream=True,
        verbose=False,
    )
    for result in predictions:
        if result.boxes is None:
            detections.append((np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)))
        else:
            detections.append((result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()))

    rows = []
    for confidence in CONFIDENCES:
        for iou in NMS_IOUS:
            errors = []
            exact = under = over = 0
            dense_errors = []
            for (boxes, scores), target in zip(detections, truth):
                active = scores >= confidence
                predicted = nms_count(boxes[active], scores[active], iou)
                delta = predicted - target
                errors.append(abs(delta))
                exact += int(delta == 0)
                under += int(delta < 0)
                over += int(delta > 0)
                if target >= 5:
                    dense_errors.append(abs(delta))
            rows.append({
                "confidence": confidence,
                "nms_iou": iou,
                "count_mae": round(mean(errors), 4),
                "exact_images": exact,
                "images": len(images),
                "under_count": under,
                "over_count": over,
                "dense_count_mae": round(mean(dense_errors), 4) if dense_errors else "",
            })

    rows.sort(key=lambda row: (row["count_mae"], abs(row["under_count"] - row["over_count"])))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Validation images: {len(images)}; annotations: {sum(truth)}")
    print("Best settings (validation only):")
    for row in rows[:8]:
        print(row)
    print(f"Full sweep: {OUTPUT}")


if __name__ == "__main__":
    main()
