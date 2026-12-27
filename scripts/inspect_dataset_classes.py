from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sack_detection" / "datasets"
OUT = ROOT / "sack_detection" / "class_review.jpg"
tiles = []
for folder in sorted(p for p in DATA.iterdir() if p.is_dir()):
    label_dir = folder / "train" / "labels"
    image_dir = folder / "train" / "images"
    found = {0: [], 1: []}
    for label in sorted(label_dir.glob("*.txt")):
        try:
            rows = label.read_text(encoding="utf-8").splitlines()
            ids = {int(row.split()[0]) for row in rows if row.strip()}
            image_path = next((image_dir / (label.stem + ext) for ext in (".jpg", ".jpeg", ".png") if (image_dir / (label.stem + ext)).exists()), None)
            if image_path is None:
                continue
            for cid in ids:
                if cid in found and len(found[cid]) < 4:
                    found[cid].append((image_path, label))
        except Exception:
            continue
    for cid, samples in found.items():
        for image_path, label_path in samples:
            im = cv2.imread(str(image_path))
            if im is None:
                continue
            h, w = im.shape[:2]
            for line in label_path.read_text(encoding="utf-8").splitlines():
                vals = line.split()
                if not vals or int(vals[0]) != cid:
                    continue
                coords = list(map(float, vals[1:]))
                if len(coords) == 4:
                    x, y, bw, bh = coords
                    pts = np.array([[x-bw/2,y-bh/2],[x+bw/2,y+bh/2]]) * [w,h]
                    x1,y1 = pts[0].astype(int); x2,y2 = pts[1].astype(int)
                    cv2.rectangle(im,(x1,y1),(x2,y2),(0,255,0),2)
                elif len(coords) >= 6 and len(coords) % 2 == 0:
                    pts = (np.array(coords).reshape(-1,2) * [w,h]).astype(np.int32)
                    cv2.polylines(im,[pts],True,(0,255,0),2)
            im = cv2.resize(im, (480, 320))
            title = f"{folder.name[:24]} | class {cid} | {image_path.name[:28]}"
            cv2.putText(im,title,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),3,cv2.LINE_AA)
            cv2.putText(im,title,(5,20),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
            tiles.append(im)
canvas = np.full((320 * ((len(tiles)+1)//2), 960, 3), 245, np.uint8)
for i, tile in enumerate(tiles):
    y, x = divmod(i, 2)
    canvas[y*320:(y+1)*320, x*480:(x+1)*480] = tile
cv2.imwrite(str(OUT), canvas)
print(OUT)
