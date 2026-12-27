from __future__ import annotations

from pathlib import Path
from statistics import mean

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = ROOT / "sack_detection" / "accurate_model" / "detection_ready" / "test"
WEIGHTS = ROOT / "runs" / "detect" / "outputs" / "yolo" / "accurate-model-v1" / "weights" / "best.pt"
CONFIDENCE = 0.35
NMS_IOU = 0.45
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    images = sorted(path for path in (TEST_ROOT / "images").iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if not images or not WEIGHTS.is_file():
        raise SystemExit("The trained checkpoint or held-out test split is missing.")
    labels = TEST_ROOT / "labels"
    truth = {
        path.name: sum(1 for row in (labels / f"{path.stem}.txt").read_text(encoding="utf-8").splitlines() if row.strip())
        if (labels / f"{path.stem}.txt").exists() else 0
        for path in images
    }
    model = YOLO(str(WEIGHTS))
    results = model.predict(
        source=[str(path) for path in images],
        conf=CONFIDENCE,
        iou=NMS_IOU,
        imgsz=640,
        device="cpu",
        stream=True,
        verbose=False,
    )
    errors, dense_errors = [], []
    exact = under = over = 0
    for result in results:
        target = truth[Path(result.path).name]
        predicted = len(result.boxes) if result.boxes is not None else 0
        delta = predicted - target
        errors.append(abs(delta))
        exact += int(delta == 0)
        under += int(delta < 0)
        over += int(delta > 0)
        if target >= 5:
            dense_errors.append(abs(delta))
    print(f"Split: test; images={len(images)}; labels={sum(truth.values())}")
    print(f"Settings: confidence={CONFIDENCE}; NMS IoU={NMS_IOU}; imgsz=640")
    print(f"Count MAE: {mean(errors):.3f}")
    print(f"Exact count: {exact}/{len(images)}")
    print(f"Under-count images: {under}; over-count images: {over}")
    if dense_errors:
        print(f"Dense-image MAE (5+ bags): {mean(dense_errors):.3f}")


if __name__ == "__main__":
    main()
