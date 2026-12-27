from pathlib import Path
from statistics import mean

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
IMAGES = sorted((ROOT / "test" / "images").glob("*"))
WEIGHTS = ROOT / "runs" / "detect" / "outputs" / "yolo" / "sackbag-v1" / "weights" / "best.pt"
CONFIGS = [
    {"conf": 0.25, "imgsz": 640, "iou": 0.70},
    {"conf": 0.15, "imgsz": 640, "iou": 0.70},
    {"conf": 0.10, "imgsz": 640, "iou": 0.70},
    {"conf": 0.15, "imgsz": 960, "iou": 0.70},
    {"conf": 0.15, "imgsz": 960, "iou": 0.85},
    {"conf": 0.25, "imgsz": 960, "iou": 0.70},
    {"conf": 0.25, "imgsz": 640, "iou": 0.60},
    {"conf": 0.35, "imgsz": 640, "iou": 0.70},
]


def truth_count(image_path: Path) -> int:
    label_path = ROOT / "test" / "labels" / f"{image_path.stem}.txt"
    return sum(1 for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()) if label_path.exists() else 0


def main() -> None:
    model = YOLO(str(WEIGHTS))
    truth = {path.name: truth_count(path) for path in IMAGES}
    print(f"test images={len(IMAGES)} labeled bags={sum(truth.values())}")
    print("conf imgsz iou MAE exact_match under_count_over_count dense_MAE")
    for config in CONFIGS:
        errors = []
        exact = 0
        under = over = 0
        dense_errors = []
        results = model.predict(
            source=[str(path) for path in IMAGES],
            conf=config["conf"],
            imgsz=config["imgsz"],
            iou=config["iou"],
            device="cpu",
            stream=True,
            verbose=False,
        )
        for result in results:
            name = Path(result.path).name
            target = truth[name]
            predicted = len(result.boxes)
            delta = predicted - target
            errors.append(abs(delta))
            exact += int(delta == 0)
            under += int(delta < 0)
            over += int(delta > 0)
            if target >= 5:
                dense_errors.append(abs(delta))
        print(
            f"{config['conf']:.2f} {config['imgsz']} {config['iou']:.2f} "
            f"{mean(errors):.3f} {exact}/{len(IMAGES)} {under} {over} "
            f"{mean(dense_errors):.3f}" if dense_errors else
            f"{config['conf']:.2f} {config['imgsz']} {config['iou']:.2f} "
            f"{mean(errors):.3f} {exact}/{len(IMAGES)} {under} {over} n/a"
        )


if __name__ == "__main__":
    main()
