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
CONF = 0.25
MODEL_SIZE = 640


def truth_count(image_path: Path) -> int:
    label_path = LABEL_DIR / f"{image_path.stem}.txt"
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()) if label_path.exists() else 0


def starts(length: int, tile: int, overlap: float) -> list[int]:
    if length <= tile:
        return [0]
    stride = max(1, round(tile * (1.0 - overlap)))
    offsets = list(range(0, length - tile + 1, stride))
    if offsets[-1] != length - tile:
        offsets.append(length - tile)
    return offsets


def tiles(image: np.ndarray, tile_size: int, overlap: float) -> tuple[list[np.ndarray], list[tuple[int, int]]]:
    height, width = image.shape[:2]
    tile_width = min(tile_size, width)
    tile_height = min(tile_size, height)
    crops, offsets = [], []
    for top in starts(height, tile_height, overlap):
        for left in starts(width, tile_width, overlap):
            crops.append(image[top : top + tile_height, left : left + tile_width])
            offsets.append((left, top))
    return crops, offsets


def merge_boxes(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.70) -> int:
    if len(boxes) == 0:
        return 0
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        if order.size == 1:
            break
        rest = order[1:]
        x1 = np.maximum(boxes[index, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[index, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[index, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[index, 3], boxes[rest, 3])
        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_a = np.maximum(0, boxes[index, 2] - boxes[index, 0]) * np.maximum(0, boxes[index, 3] - boxes[index, 1])
        area_b = np.maximum(0, boxes[rest, 2] - boxes[rest, 0]) * np.maximum(0, boxes[rest, 3] - boxes[rest, 1])
        union = area_a + area_b - intersection + 1e-9
        order = rest[(intersection / union) <= iou_threshold]
    return len(keep)


def predict_tiled(model: YOLO, image: np.ndarray, tile_size: int, overlap: float) -> int:
    crops, offsets = tiles(image, tile_size, overlap)
    predictions = model.predict(crops, conf=CONF, imgsz=MODEL_SIZE, iou=0.70, device="cpu", verbose=False)
    all_boxes, all_scores = [], []
    for prediction, (left, top) in zip(predictions, offsets):
        if prediction.boxes is None or len(prediction.boxes) == 0:
            continue
        boxes = prediction.boxes.xyxy.cpu().numpy().astype(np.float32)
        boxes[:, [0, 2]] += left
        boxes[:, [1, 3]] += top
        all_boxes.extend(boxes.tolist())
        all_scores.extend(prediction.boxes.conf.cpu().numpy().tolist())
    return merge_boxes(np.asarray(all_boxes, dtype=np.float32), np.asarray(all_scores, dtype=np.float32))


def main() -> None:
    model = YOLO(str(WEIGHTS))
    cases = [("full-960", 0, 0.0), ("tile-384-overlap25", 384, 0.25), ("tile-512-overlap25", 512, 0.25)]
    print("method MAE exact_match undercount overcount dense_MAE")
    for name, tile_size, overlap in cases:
        errors, dense_errors = [], []
        exact = under = over = 0
        if tile_size == 0:
            predictions = model.predict([str(path) for path in IMAGES], conf=CONF, imgsz=960, iou=0.70, device="cpu", stream=True, verbose=False)
            predicted_counts = {Path(prediction.path).name: len(prediction.boxes) for prediction in predictions}
        else:
            predicted_counts = {}
            for path in IMAGES:
                image = cv2.imread(str(path))
                predicted_counts[path.name] = predict_tiled(model, image, tile_size, overlap)
        for path in IMAGES:
            actual, predicted = truth_count(path), predicted_counts[path.name]
            error = predicted - actual
            errors.append(abs(error))
            exact += int(error == 0)
            under += int(error < 0)
            over += int(error > 0)
            if actual >= 5:
                dense_errors.append(abs(error))
        print(f"{name} {mean(errors):.3f} {exact}/{len(IMAGES)} {under} {over} {mean(dense_errors):.3f}", flush=True)


if __name__ == "__main__":
    main()
