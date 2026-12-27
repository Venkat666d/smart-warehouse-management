from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "sack_detection" / "datasets"
VIDEO_ROOT = ROOT / "sack_detection" / "videos"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_dataset(folder: Path) -> dict:
    config = folder / "data.yaml"
    config_text = config.read_text(encoding="utf-8", errors="replace") if config.exists() else ""
    names = []
    in_names = False
    for line in config_text.splitlines():
        if line.strip().startswith("names:"):
            in_names = True
            tail = line.split(":", 1)[1].strip()
            if tail.startswith("["):
                names = [part.strip().strip("'\"") for part in tail.strip("[]").split(",")]
                in_names = False
                break
            continue
        if in_names:
            if line and not line[0].isspace():
                break
            item = line.strip()
            if ":" in item:
                _, value = item.split(":", 1)
                names.append(value.strip().strip("'\""))

    stats = {
        "folder": folder.name,
        "names": names,
        "splits": {},
        "hashes": {},
        "sample_by_class": defaultdict(list),
        "formats": Counter(),
        "invalid_labels": [],
    }
    for split in ("train", "valid", "test"):
        image_dir, label_dir = folder / split / "images", folder / split / "labels"
        images = sorted(p for p in image_dir.glob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS) if image_dir.exists() else []
        totals = Counter()
        per_image = []
        polygons = 0
        for image in images:
            stats["formats"][image.suffix.lower()] += 1
            label = label_dir / f"{image.stem}.txt"
            if not label.exists():
                continue
            count = 0
            for line_number, line in enumerate(label.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if not line.strip():
                    continue
                values = line.split()
                try:
                    class_id = int(float(values[0]))
                    nums = [float(value) for value in values[1:]]
                    if len(nums) == 4:
                        pass
                    elif len(nums) >= 6 and len(nums) % 2 == 0:
                        polygons += 1
                    else:
                        raise ValueError(f"unexpected annotation column count={len(values)}")
                    if not all(0.0 <= value <= 1.0 for value in nums):
                        raise ValueError("normalized coordinate outside [0, 1]")
                except Exception as exc:
                    stats["invalid_labels"].append(f"{split}/{label.name}:{line_number}: {exc}")
                    continue
                totals[class_id] += 1
                count += 1
                if len(stats["sample_by_class"][class_id]) < 3:
                    stats["sample_by_class"][class_id].append(f"{split}/{image.name}")
            per_image.append(count)
        stats["splits"][split] = {
            "images": len(images),
            "labels": sum(per_image),
            "classes": dict(sorted(totals.items())),
            "images_5plus": sum(value >= 5 for value in per_image),
            "max_boxes": max(per_image, default=0),
        }
        for image in images:
            stats["hashes"][image_hash(image)] = f"{split}/{image.name}"
    stats["sample_by_class"] = dict(stats["sample_by_class"])
    stats["formats"] = dict(stats["formats"])
    stats["polygons"] = polygons
    return stats


def audit_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS) if opened else 0
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) if opened else 0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) if opened else 0
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) if opened else 0
    cap.release()
    return {
        "name": path.name,
        "mb": round(path.stat().st_size / (1024 * 1024), 1),
        "readable": opened,
        "width": int(width),
        "height": int(height),
        "fps": round(fps, 2),
        "frames": int(frame_count),
        "duration_sec": round(frame_count / fps, 1) if fps else None,
    }


def main() -> None:
    all_hashes: dict[str, list[str]] = defaultdict(list)
    for folder in sorted(DATA_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        result = audit_dataset(folder)
        print(f"DATASET {result['folder']}")
        print(f"  class_names={result['names']}")
        print(f"  formats={result['formats']} polygons={result['polygons']} invalid_labels={len(result['invalid_labels'])}")
        print(f"  class_examples={result['sample_by_class']}")
        for split, values in result["splits"].items():
            print(f"  {split}: {values}")
        for digest, file_name in result["hashes"].items():
            all_hashes[digest].append(f"{result['folder']}/{file_name}")
    duplicates = [files for files in all_hashes.values() if len(files) > 1]
    print(f"EXACT_DUPLICATE_GROUPS_ACROSS_NEW_DATASETS {len(duplicates)}")
    for files in duplicates[:20]:
        print(f"  {files}")
    print("VIDEOS")
    for path in sorted(VIDEO_ROOT.glob("*")):
        if path.is_file():
            print(f"  {audit_video(path)}")


if __name__ == "__main__":
    main()
