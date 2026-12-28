# Run the Godown Management System

The app uses a **local YOLOv8 model trained only on the Gunny Bags dataset** linked below. It does not send uploaded images to Roboflow. The dataset export must be downloaded and extracted before training.

Dataset: [Gunny Bags by bhavesh](https://universe.roboflow.com/bhavesh-cackk/gunny-bags-ggndq), version 1, 2,186 images, one bag class, CC BY 4.0.

## 1. Download and extract the project datasets

Download `smart-warehouse-project-data-v1.zip` from the public [Project data v1 release](https://github.com/Venkat666d/smart-warehouse-management/releases/tag/project-data-v1). Extract the archive into the project root, `D:\\sackBag.v1i.yolov8`. It restores the root `train/`, `valid/`, and `test/` folders and the exported sources under `sack_detection/`. The app itself can run using the bundled checkpoint without this archive; the data is needed for training and review.

The trained model used by the app came from the Gunny Bags export at:

```text
sack_detection/accurate_model/gunny bags.v1i.yolov8/
```

The extracted tree must contain one YOLOv8 export with this structure:

```text
sack_detection/accurate_model/<export-folder>/
  data.yaml
  train/images/
  train/labels/
  valid/images/    (or val/images/)
  valid/labels/    (or val/labels/)
  test/images/
  test/labels/
```

The archive also includes `detection_ready/`, a normalized copy created by the training script. The script ignores that generated folder when selecting the source export. Source links and license information are in [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) and the dataset README files.

## 2. Train and evaluate this dataset

From the project root in PowerShell:

```powershell
cd D:\sackBag.v1i.yolov8
.\.venv-yolo\Scripts\Activate.ps1
python scripts\train_accurate_model.py
```

The script checks the exported YAML and split folders, then converts any polygon rows to enclosing boxes so mixed box/polygon label files are not dropped. It trains YOLOv8 Nano for up to 40 epochs at 640px with early stopping. It uses CUDA if PyTorch can see a CUDA GPU; otherwise it uses CPU. It evaluates the best checkpoint on the held-out test split when available.

Training writes its best checkpoint to:

```text
runs/detect/outputs/yolo/accurate-model-v1/weights/best.pt
```

The repository includes the trained checkpoint used by the app at `models/gunny-bags-best.pt`. After retraining, copy the new `best.pt` there to update app inference.

The completed run used all 40 epochs. Its held-out test split contained 220 images and 3,756 instances; the best checkpoint scored precision 0.790, recall 0.792, mAP50 0.841, and mAP50-95 0.546. A validation-only count sweep selected confidence 0.35 and NMS IoU 0.45 to reduce false positives; the full sweep is saved to `runs/detect/outputs/yolo/accurate-model-v1/threshold_benchmark.csv`. At those settings, the held-out test count MAE was 3.441 bags, with exact count on 111 of 220 images.

To check progress from another PowerShell window:

```powershell
$csv = "runs/detect/outputs/yolo/accurate-model-v1/results.csv"
if (Test-Path $csv) {
    $last = Import-Csv $csv | Select-Object -Last 1
    "Completed epoch: $($last.epoch) / 40"
    "Validation mAP50: $($last.'metrics/mAP50(B)')"
} else {
    "The first epoch has not completed yet."
}
```

This training uses only the new Gunny Bags dataset for fine-tuning. YOLOv8 Nano starts from generic COCO pretrained weights. Keep the training output and test metrics for the review; the public project’s published score is not a substitute for this run’s test results.

## 3. Start the API

In a PowerShell terminal at the project root:

```powershell
cd D:\sackBag.v1i.yolov8
.\.venv-yolo\Scripts\Activate.ps1
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Check `http://127.0.0.1:8000/api/health`. After training, it should show `"provider": "local-ultralytics"` and `"model_available": true`.

## 4. Start the frontend

In a second PowerShell terminal:

```powershell
cd D:\sackBag.v1i.yolov8\frontend
npm.cmd run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173/`. Upload an image or video, adjust confidence if needed, and click **Detect bags**. Images return visible bag boxes and a count. Videos are processed frame-by-frame with local detections and a lightweight IoU tracker. A track must appear in at least 3 frames to count, and it is retained across up to 45 missed frames. The browser preview and download use a VP8 WebM. The processed video is kept in the system temp folder for up to 24 hours.

Video counts are estimates. If a bag is fully obscured or leaves view for more than 45 frames, it can receive a new ID when it returns. Crowded overlapping bags can also cause track swaps. Validate unique counts on representative clips before using them as inventory totals.

## Train the same dataset in Google Colab

1. In File Explorer, zip the extracted export folder `sack_detection/accurate_model/gunny bags.v1i.yolov8/`. The ZIP should contain `data.yaml`, `train/`, `valid/`, and `test/` at its top level.
2. Open Google Colab and choose **File → Upload notebook**. Select `accurate_model_colab_training.ipynb` from this project.
3. In Colab, choose **Runtime → Change runtime type → T4 GPU** if available.
4. Run the notebook cells in order. When prompted, select the dataset ZIP.
5. The notebook evaluates the held-out test split and copies `best.pt`, `results.csv`, and the plots to `MyDrive/Godown-Tracking-System/accurate-model-v1-colab/`.

The Colab notebook uses the same split, polygon-to-box normalization, and training settings as the local script. Keep its metrics separate from the local run when presenting results.

## Useful paths

| Purpose | Path |
| --- | --- |
| Dataset export location | `sack_detection/accurate_model/` |
| Training script | `scripts/train_accurate_model.py` |
| Colab notebook | `accurate_model_colab_training.ipynb` |
| Local inference API | `backend/main.py` |
| Annotated app | `frontend/src/App.jsx` |
| App checkpoint | `models/gunny-bags-best.pt` |
| Latest training output | `runs/detect/outputs/yolo/accurate-model-v1/weights/best.pt` |
| Training metrics | `runs/detect/outputs/yolo/accurate-model-v1/results.csv` |

The model can still miss bags that are tiny, obscured, or visually different from the training examples. Check the held-out test images and sample godown images before presenting the count as accurate.
