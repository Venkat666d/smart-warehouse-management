from __future__ import annotations

import csv
import hashlib
import re
import shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "sack_detection" / "combined-yolo"
SOURCES = [
    ("baseline", ROOT),
    ("counting_bags_for_labours", ROOT / "sack_detection" / "datasets" / "Counting Bags for Labours.v1i.yolov8"),
    ("gunny_bags_merged", ROOT / "sack_detection" / "datasets" / "gunny_bags_merged.v1i.yolov8"),
]
EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def phash(path: Path) -> int:
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"cannot decode image {path}")
    dct = cv2.dct(cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA).astype("float32"))[:8, :8]
    values = dct.flatten()
    median = sorted(values[1:])[31]
    return sum((1 << bit) for bit, value in enumerate(values) if value > median)


class BKNode:
    def __init__(self, value: int, index: int):
        self.value = value
        self.items = [index]
        self.children = {}

    def add(self, value: int, index: int):
        distance = (self.value ^ value).bit_count()
        if distance == 0:
            self.items.append(index)
        elif distance in self.children:
            self.children[distance].add(value, index)
        else:
            self.children[distance] = BKNode(value, index)

    def query(self, value: int, radius: int):
        distance = (self.value ^ value).bit_count()
        if distance <= radius:
            yield from self.items
        for edge, child in self.children.items():
            if distance - radius <= edge <= distance + radius:
                yield from child.query(value, radius)


def group_similar_images(paths: list[Path]) -> list[int]:
    parent = list(range(len(paths)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def union(first, second):
        a, b = find(first), find(second)
        if a != b:
            parent[b] = a
    tree = None
    for index, path in enumerate(paths):
        value = phash(path)
        if tree is None:
            tree = BKNode(value, index)
            continue
        for match in tree.query(value, 3):
            union(index, match)
        tree.add(value, index)
    # Consecutive sampled frames from one source video must stay in one split,
    # even when the scene changes enough to exceed the pHash distance threshold.
    sequence_owner = {}
    for index, path in enumerate(paths):
        match = re.match(r"^(compressed_sackbag\d+youtube\d+)_\d+_png", path.stem)
        if not match:
            match = re.match(r"^(.+_mp4)-\d+_jpg", path.stem)
        if match:
            key = (str(path.parent.parent.parent), match.group(1))
            if key in sequence_owner:
                union(index, sequence_owner[key])
            else:
                sequence_owner[key] = index
    return [find(index) for index in range(len(paths))]


def parse_label(path: Path):
    records, polygons = [], 0
    if not path.exists():
        return records, polygons
    for line_num, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        class_id = int(fields[0])
        coordinates = [float(value) for value in fields[1:]]
        if len(coordinates) == 4:
            x, y, w, h = coordinates
        elif len(coordinates) >= 6 and len(coordinates) % 2 == 0:
            polygons += 1
            xs, ys = coordinates[0::2], coordinates[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            raise ValueError(f"{path}:{line_num}: unsupported YOLO row with {len(fields)} columns")
        vals = (x, y, w, h)
        if not all(0 <= value <= 1 for value in vals) or w <= 0 or h <= 0:
            raise ValueError(f"{path}:{line_num}: invalid normalized box {vals}")
        records.append((0, *vals))
    return records, polygons


def main():
    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    records, totals, exact_hashes = [], Counter(), {}
    for source_name, source_root in SOURCES:
        for split in ("train", "valid", "test"):
            image_dir, label_dir = source_root / split / "images", source_root / split / "labels"
            for image_path in sorted(image_dir.iterdir() if image_dir.exists() else []):
                if image_path.suffix.lower() not in EXTS:
                    continue
                labels, polygons = parse_label(label_dir / (image_path.stem + ".txt"))
                digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
                if digest in exact_hashes:
                    # Prefer first copy, whose labels have already been recorded.
                    continue
                exact_hashes[digest] = f"{source_name}/{split}/{image_path.name}"
                records.append({
                    "source": source_name,
                    "source_split": split,
                    "source_image": image_path,
                    "labels": labels,
                    "polygon_instances_converted_to_boxes": polygons,
                    "sha256": digest,
                })
    groups = group_similar_images([record["source_image"] for record in records])
    members = {}
    for index, group in enumerate(groups):
        members.setdefault(group, []).append(index)
    # Deterministic group-level 80/10/10 split. A size-aware greedy assignment
    # avoids a video sequence landing entirely in train by chance.
    group_items = list(members.items())
    group_items.sort(key=lambda pair: hashlib.sha256(
        min(str(records[i]["source_image"].relative_to(ROOT)) for i in pair[1]).encode()
    ).hexdigest())
    group_items.sort(key=lambda pair: len(pair[1]), reverse=True)
    target = {"train": len(records) * .80, "valid": len(records) * .10, "test": len(records) * .10}
    current = Counter()
    group_split = {}
    for group, indices in group_items:
        split = max(target, key=lambda key: (target[key] - current[key]) / target[key])
        group_split[group] = split
        current[split] += len(indices)
    manifest_rows, annotation_rows = [], []
    for index, record in enumerate(records):
        split = group_split[groups[index]]
        image_path = record["source_image"]
        dest_dir = OUTPUT / split / "images"
        dest_labels = OUTPUT / split / "labels"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_labels.mkdir(parents=True, exist_ok=True)
        stem = f"{record['source']}_{image_path.stem}_{record['sha256'][:12]}"
        dest_image = dest_dir / f"{stem}{image_path.suffix.lower()}"
        shutil.copy2(image_path, dest_image)
        label_path = dest_labels / f"{stem}.txt"
        label_path.write_text("".join(f"0 {x:.8f} {y:.8f} {w:.8f} {h:.8f}\n" for _, x, y, w, h in record["labels"]), encoding="utf-8")
        manifest_rows.append({
            "source": record["source"],
            "original_split": record["source_split"],
            "grouped_split": split,
            "source_image": str(image_path.relative_to(ROOT)),
            "combined_image": str(dest_image.relative_to(ROOT)),
            "combined_label": str(label_path.relative_to(ROOT)),
            "instances": len(record["labels"]),
            "polygon_instances_converted_to_boxes": record["polygon_instances_converted_to_boxes"],
            "sha256": record["sha256"],
        })
        totals[(record["source"], split, "images")] += 1
        totals[(record["source"], split, "instances")] += len(record["labels"])
        totals[(record["source"], split, "polygons")]+=record["polygon_instances_converted_to_boxes"]
        for object_index, (_, x, y, w, h) in enumerate(record["labels"], 1):
            annotation_rows.append({
                "image": str(dest_image.relative_to(ROOT)), "source": record["source"], "split": split,
                "class_id": 0, "class_name": "sack-Bags", "object_index": object_index,
                "x_center_normalized": f"{x:.8f}", "y_center_normalized": f"{y:.8f}",
                "width_normalized": f"{w:.8f}", "height_normalized": f"{h:.8f}",
            })
    with (OUTPUT / "dataset_manifest.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_rows[0].keys())
        writer.writeheader()
        writer.writerows(manifest_rows)
    with (OUTPUT / "annotations.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=annotation_rows[0].keys())
        writer.writeheader()
        writer.writerows(annotation_rows)
    (OUTPUT / "data.yaml").write_text(
        "path: sack_detection/combined-yolo\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 1\nnames:\n  0: sack-Bags\n",
        encoding="utf-8",
    )
    print(f"combined dataset: {OUTPUT}")
    print(f"images: {len(manifest_rows)}; annotation rows: {len(annotation_rows)}; perceptual groups: {len(members)}")
    for key, value in sorted(totals.items()):
        print(f"{key[0]} {key[1]} {key[2]}: {value}")


if __name__ == "__main__":
    main()
