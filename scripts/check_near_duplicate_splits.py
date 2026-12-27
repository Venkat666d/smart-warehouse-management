from collections import Counter, defaultdict
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parents[1]
folders = [ROOT, *(p for p in (ROOT / "sack_detection" / "datasets").iterdir() if p.is_dir())]
records = []
hash_to_items = defaultdict(list)
for folder in folders:
    for split in ("train", "valid", "test"):
        image_dir = folder / split / "images"
        if not image_dir.is_dir():
            continue
        for path in image_dir.iterdir():
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            resized = cv2.resize(image, (32, 32), interpolation=cv2.INTER_AREA)
            dct = cv2.dct(resized.astype("float32"))[:8, :8]
            med = sorted(dct.flatten()[1:])[31]
            value = 0
            for bit, coefficient in enumerate(dct.flatten()):
                if coefficient > med:
                    value |= 1 << bit
            records.append((value, f"{folder.name}/{split}/{path.name}"))
            hash_to_items[value].append(len(records) - 1)

parent = list(range(len(records)))
def find(i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

class BKNode:
    def __init__(self, value):
        self.value, self.items, self.children = value, [], {}
    def add(self, value, item):
        distance = (self.value ^ value).bit_count()
        if distance == 0:
            self.items.append(item)
        elif distance in self.children:
            self.children[distance].add(value, item)
        else:
            self.children[distance] = BKNode(value)
            self.children[distance].items.append(item)
    def query(self, value, radius):
        distance = (self.value ^ value).bit_count()
        if distance <= radius:
            yield from self.items
        for edge, child in self.children.items():
            if distance - radius <= edge <= distance + radius:
                yield from child.query(value, radius)

tree = None
for i, (value, _) in enumerate(records):
    if tree is None:
        tree = BKNode(value)
        tree.items.append(i)
        continue
    for match in tree.query(value, 3):
        union(i, match)
    tree.add(value, i)

components = defaultdict(list)
for i, record in enumerate(records):
    components[find(i)].append(record[1])
sizes = Counter(len(items) for items in components.values())
cross_split = [items for items in components.values() if len({path.split("/")[1] for path in items}) > 1]
print("pHash connected components with Hamming distance <=3")
print("images:", len(records), "components:", len(components), "multi-image components:", sum(n > 1 for n in sizes.elements()))
print("component size histogram (size -> number):", dict(sorted(Counter(sizes.elements()).items())[:30]))
print("components crossing train/valid/test:", len(cross_split))
for files in sorted(cross_split, key=len, reverse=True)[:25]:
    print("  size", len(files), " | ".join(files[:8]))
