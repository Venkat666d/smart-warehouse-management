from __future__ import annotations

import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATASET_PARENT = ROOT / "sack_detection" / "accurate_model"
OUTPUT_PROJECT = ROOT / "runs" / "detect" / "outputs" / "yolo"
RUN_NAME = "accurate-model-v1"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_dataset() -> tuple[Path, dict]:
    if not DATASET_PARENT.exists():
        raise SystemExit(f"Dataset folder does not exist: {DATASET_PARENT}")

    matches: list[tuple[Path, dict]] = []
    for yaml_path in DATASET_PARENT.rglob("*.yaml"):
        if yaml_path.name.lower() not in {"data.yaml", "data.yml"}:
            continue
        if "detection_ready" in yaml_path.parts:
            continue
        try:
            config = yaml.safe_load(yaml_path.read_text(encoding="utf-8-sig")) or {}
        except (OSError, yaml.YAMLError):
            continue
        if not isinstance(config, dict) or not config.get("train") or not config.get("val"):
            continue
        dataset_root = yaml_path.parent
        train_images = dataset_root / "train" / "images"
        validation_images = any((dataset_root / name / "images").is_dir() for name in ("valid", "val"))
        if train_images.is_dir() and validation_images:
            matches.append((yaml_path, config))

    if len(matches) != 1:
        paths = "\n".join(f"  {path}" for path, _ in matches) or "  none"
        raise SystemExit(
            "Expected exactly one extracted Roboflow YOLOv8 dataset under "
            f"{DATASET_PARENT}, found {len(matches)}.\n"
            f"Matching data.yaml files:\n{paths}\n"
            "Extract the Gunny Bags export there and remove/relocate other exports from this folder."
        )
    return matches[0]


def split_folder(config: dict, dataset_root: Path, name: str) -> Path:
    raw = config.get(name)
    if not raw:
        return dataset_root / "missing"
    path = Path(str(raw))
    if path.is_absolute():
        return path
    configured_root = Path(str(config.get("path", ".")))
    if not configured_root.is_absolute():
        configured_root = dataset_root / configured_root
    return (configured_root / path).resolve()


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def convert_label_line(line: str) -> tuple[str, bool]:
    values = [float(value) for value in line.split()]
    if len(values) < 5 or not values[0].is_integer():
        raise ValueError("expected class ID and normalized box or polygon coordinates")
    class_id = int(values[0])
    coords = values[1:]
    if len(coords) == 4:
        x, y, width, height = coords
        converted = False
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs, ys = coords[0::2], coords[1::2]
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        x, y = (left + right) / 2, (top + bottom) / 2
        width, height = right - left, bottom - top
        converted = True
    else:
        raise ValueError("expected 4 box values or at least 3 polygon points")
    if not all(0 <= value <= 1 for value in (x, y, width, height)) or width <= 0 or height <= 0:
        raise ValueError("box coordinates are outside the normalized 0..1 range")
    return f"{class_id} {x:.8f} {y:.8f} {width:.8f} {height:.8f}", converted


def prepare_detection_dataset(source_root: Path, class_name: str) -> tuple[Path, dict[str, int]]:
    target_root = DATASET_PARENT / "detection_ready"
    summary = {"images": 0, "box_rows": 0, "polygon_rows_converted": 0, "missing_label_files": 0}
    splits = {"train": "train", "val": "valid" if (source_root / "valid" / "images").is_dir() else "val", "test": "test"}
    prepared: dict[str, list[tuple[Path, list[str]]]] = {}
    errors: list[str] = []

    for output_split, input_split in splits.items():
        images_dir = source_root / input_split / "images"
        labels_dir = source_root / input_split / "labels"
        if not images_dir.is_dir():
            if output_split == "test":
                continue
            raise SystemExit(f"Required image split is missing: {images_dir}")
        prepared[output_split] = []
        for image_path in sorted(images_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            label_path = labels_dir / f"{image_path.stem}.txt"
            output_lines: list[str] = []
            if label_path.is_file():
                for line_number, line in enumerate(label_path.read_text(encoding="utf-8-sig").splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        converted_line, was_polygon = convert_label_line(line)
                        output_lines.append(converted_line)
                        summary["polygon_rows_converted" if was_polygon else "box_rows"] += 1
                    except (ValueError, OverflowError) as exc:
                        errors.append(f"{label_path}:{line_number}: {exc}")
            else:
                summary["missing_label_files"] += 1
            prepared[output_split].append((image_path, output_lines))
            summary["images"] += 1

    if errors:
        raise SystemExit("Invalid annotations found; training stopped before data copy:\n" + "\n".join(errors[:20]))

    for output_split, items in prepared.items():
        images_out = target_root / output_split / "images"
        labels_out = target_root / output_split / "labels"
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        for image_path, label_lines in items:
            shutil.copy2(image_path, images_out / image_path.name)
            (labels_out / f"{image_path.stem}.txt").write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8"
            )

    normalized = {
        "path": str(target_root.resolve()),
        "train": "train/images",
        "val": "val/images",
        "names": {0: class_name},
        "nc": 1,
    }
    if "test" in prepared:
        normalized["test"] = "test/images"
    normalized_yaml = target_root / "data.yaml"
    normalized_yaml.write_text(yaml.safe_dump(normalized, sort_keys=False), encoding="utf-8")
    return normalized_yaml, summary


def main() -> None:
    yaml_path, source_config = find_dataset()
    dataset_root = yaml_path.parent
    train_images = dataset_root / "train" / "images"
    valid_name = "valid" if (dataset_root / "valid" / "images").is_dir() else "val"
    valid_images = dataset_root / valid_name / "images"
    names = source_config.get("names", {})
    class_names = list(names.values()) if isinstance(names, dict) else list(names or [])
    if len(class_names) != 1:
        raise SystemExit(f"Expected the linked dataset's single bag class, found: {class_names}")

    train_count = count_images(train_images)
    valid_count = count_images(valid_images)
    test_images = dataset_root / "test" / "images"
    test_count = count_images(test_images)
    if not train_count or not valid_count:
        raise SystemExit(f"Dataset split is empty: train={train_count}, validation={valid_count}")

    normalized_yaml, label_summary = prepare_detection_dataset(dataset_root, str(class_names[0]))

    print(f"Dataset export: {yaml_path}")
    print(f"Class: {class_names[0]}")
    print(f"Images: train={train_count}, validation={valid_count}, test={test_count}")
    print(
        "Normalized annotations: "
        f"box rows={label_summary['box_rows']}, "
        f"polygon rows converted to boxes={label_summary['polygon_rows_converted']}, "
        f"images without label files={label_summary['missing_label_files']}"
    )
    print(f"Training-ready dataset: {normalized_yaml.parent}")
    print("Training uses this dataset only; the model starts from generic YOLOv8 Nano pretrained weights.")
    print(f"Checkpoint destination: {OUTPUT_PROJECT / RUN_NAME / 'weights' / 'best.pt'}")

    model = YOLO(str(ROOT / "yolov8n.pt"))
    model.train(
        data=str(normalized_yaml),
        epochs=40,
        imgsz=640,
        batch=8,
        workers=2,
        patience=10,
        project=str(OUTPUT_PROJECT),
        name=RUN_NAME,
        device=0 if __import__("torch").cuda.is_available() else "cpu",
        exist_ok=True,
    )

    best_path = OUTPUT_PROJECT / RUN_NAME / "weights" / "best.pt"
    if not best_path.is_file():
        raise SystemExit(f"Training ended without the expected checkpoint: {best_path}")
    if test_count:
        print("Evaluating the best checkpoint against the held-out test split...")
        YOLO(str(best_path)).val(data=str(normalized_yaml), split="test", imgsz=640, batch=8)
    print(f"Training complete. App checkpoint: {best_path}")


if __name__ == "__main__":
    main()
