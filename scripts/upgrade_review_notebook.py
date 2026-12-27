import json
from pathlib import Path

notebook_path = Path(__file__).resolve().parents[1] / "review_1_training.ipynb"
notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
notebook["cells"][1]["source"] = [
    "from pathlib import Path\n",
    "import os, sys, csv, shutil\n",
    "IN_COLAB = Path('/content').exists()\n",
    "if IN_COLAB:\n",
    "    from google.colab import drive\n",
    "    drive.mount('/content/drive')\n",
    "    DRIVE_PROJECT = Path('/content/drive/MyDrive/Godown-Tracking-System')\n",
    "    PROJECT = Path('/content/Godown-Tracking-System')\n",
    "    local_data = PROJECT / 'sack_detection' / 'combined-yolo'\n",
    "    source_data = DRIVE_PROJECT / 'sack_detection' / 'combined-yolo'\n",
    "    if not local_data.exists():\n",
    "        local_data.parent.mkdir(parents=True, exist_ok=True)\n",
    "        shutil.copytree(source_data, local_data)\n",
    "    PROJECT.mkdir(parents=True, exist_ok=True)\n",
    "    source_weights = DRIVE_PROJECT / 'yolov8n.pt'\n",
    "    if source_weights.exists() and not (PROJECT / 'yolov8n.pt').exists(): shutil.copy2(source_weights, PROJECT / 'yolov8n.pt')\n",
    "else:\n",
    "    PROJECT = Path.cwd()\n",
    "os.chdir(PROJECT)\n",
    "DATA_DIR = PROJECT / 'sack_detection' / 'combined-yolo'\n",
    "DATA_YAML = DATA_DIR / 'data.yaml'\n",
    "assert DATA_YAML.exists(), f'Missing {DATA_YAML}; in Colab put the project in MyDrive/Godown-Tracking-System.'\n",
    "print('Project:', PROJECT, '| Colab:', IN_COLAB, '| Dataset config:', DATA_YAML)"
]
install_cell = {
    "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
    "source": [
        "import subprocess\n",
        "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics==8.4.254', 'opencv-python-headless>=4.10,<5'], check=True)\n",
        "import torch, ultralytics, cv2\n",
        "print('Ultralytics', ultralytics.__version__, '| PyTorch', torch.__version__, '| CUDA', torch.cuda.is_available())\n",
        "if torch.cuda.is_available(): print('GPU:', torch.cuda.get_device_name(0))"
    ]
}
notebook["cells"].insert(2, install_cell)
count_cell = {
    "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
    "source": [
        "# Test-set count evaluation using the same CLAHE and inference settings as the API.\n",
        "import numpy as np\n",
        "def clahe_bgr(image):\n",
        "    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)\n",
        "    light, a, b = cv2.split(lab)\n",
        "    light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)\n",
        "    return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)\n",
        "test_dir = DATA_DIR / 'test' / 'images'; counts = []\n",
        "for image_path in sorted(test_dir.glob('*')):\n",
        "    if image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}: continue\n",
        "    label_path = DATA_DIR / 'test' / 'labels' / (image_path.stem + '.txt')\n",
        "    truth = sum(bool(line.strip()) for line in label_path.read_text().splitlines()) if label_path.exists() else 0\n",
        "    image = cv2.imread(str(image_path))\n",
        "    result = trained.predict(clahe_bgr(image), imgsz=960, conf=0.25, iou=0.70, verbose=False)[0]\n",
        "    predicted = len(result.boxes) if result.boxes is not None else 0\n",
        "    counts.append({'image': image_path.name, 'ground_truth': truth, 'predicted': predicted, 'absolute_error': abs(truth-predicted)})\n",
        "mae = float(np.mean([row['absolute_error'] for row in counts]))\n",
        "count_path = RUN_DIR / 'test_count_results.csv'\n",
        "with count_path.open('w', newline='', encoding='utf-8-sig') as f:\n",
        "    writer = csv.DictWriter(f, fieldnames=counts[0].keys()); writer.writeheader(); writer.writerows(counts)\n",
        "print('Test images:', len(counts), '| Count MAE:', round(mae, 4), '| CSV:', count_path)"
    ]
}
tracker_cell = {
    "cell_type": "markdown", "metadata": {},
    "source": ["## Optional: prototype video tracking\n", "\n", "ByteTrack is a tracker attached to the detector, not a sack-specific trained model. The distinct-ID total can be wrong after long occlusion or missed detections. Treat this as a prototype and validate it against manually reviewed local footage."]
}
tracker_code = {
    "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
    "source": [
        "VIDEO = PROJECT / 'sack_detection' / 'videos' / 'Cement Bags Vehicle Unloading _ Real Work Vlog.mp4'\n",
        "if VIDEO.exists():\n",
        "    seen_ids = set()\n",
        "    for frame_index, result in enumerate(trained.track(str(VIDEO), tracker='bytetrack.yaml', stream=True, persist=True, conf=0.25, imgsz=960, verbose=False)):\n",
        "        if result.boxes is not None and result.boxes.id is not None: seen_ids.update(int(v) for v in result.boxes.id.cpu().tolist())\n",
        "        if frame_index >= 299: break\n",
        "    print('Distinct ByteTrack IDs in first 300 frames (prototype):', len(seen_ids))\n",
        "else: print('Add a video to sack_detection/videos/ to run the tracking demo.')"
    ]
}
notebook["cells"].append(count_cell)
notebook["cells"].extend([tracker_cell, tracker_code])
notebook["metadata"]["colab"] = {"name": "review_1_training.ipynb", "provenance": []}
notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"updated {notebook_path}")
