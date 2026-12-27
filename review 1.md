# Review 1: Godown Management System

## Project purpose

The application accepts godown images and videos. For images it returns a visible bag count with boxes. For video it detects bags frame-by-frame, assigns short-term IDs with a lightweight IoU tracker, and counts the IDs seen across the clip. Its local stack is React, FastAPI, OpenCV, and an Ultralytics YOLO detector.

## Dataset chosen for the next training run

We selected the Roboflow Universe **gunny bags** dataset by bhavesh, version 1. The public page lists 2,186 images, one object-detection class, and a CC BY 4.0 license. The page’s published model score is mAP50 89.7%, precision 84.1%, and recall 87.4%; these are the publisher’s reported results, not results from our own evaluation.

Source: <https://universe.roboflow.com/bhavesh-cackk/gunny-bags-ggndq>

Download the YOLOv8 export and extract it under `sack_detection/accurate_model/`. Keep only this export in that folder. The training script requires `data.yaml`, `train/images`, `train/labels`, `valid/images` (or `val/images`), and the test split when included.

The export is now in `sack_detection/accurate_model/gunny bags.v1i.yolov8/`. Its split contains 1,533 train, 433 validation, and 220 test images. The first training attempt exposed mixed box and polygon rows; it was stopped before an epoch completed. The corrected run converted 24,322 polygon rows to enclosing boxes and kept 9,021 existing box rows. It completed all 40 epochs. On the held-out test split (220 images, 3,756 instances), the best checkpoint scored precision 0.790, recall 0.792, mAP50 0.841, and mAP50-95 0.546. The validation-selected confidence 0.35 / NMS IoU 0.45 produced count MAE 3.441 and exact counts on 111/220 test images. The older combined dataset and previous checkpoint are not used by the current app path.

## Training plan and artifact

Run from PowerShell at the project root:

```powershell
.\.venv-yolo\Scripts\Activate.ps1
python scripts\train_accurate_model.py
```

The script verifies there is exactly one extracted dataset, reports split sizes and class name, converts polygon labels into enclosing YOLO boxes, creates a normalized detection data YAML, and fine-tunes YOLOv8 Nano for up to 40 epochs at 640px. It uses an available CUDA GPU or CPU, applies early stopping, and evaluates the best checkpoint on the held-out test split when present.

The starting model is the generic COCO-pretrained `yolov8n.pt`. The fine-tuning images and labels come only from the selected Gunny Bags export. This gives a reproducible, reviewable run while retaining useful generic visual features from pretraining.

Expected outputs:

```text
runs/detect/outputs/yolo/accurate-model-v1/
  args.yaml
  results.csv
  weights/best.pt
  weights/last.pt
```

The web API loads `weights/best.pt` from this path. It does not call Roboflow and does not use the older checkpoint. The local model cannot run until training creates `best.pt`.

## How to explain the data to reviewers

1. Show the Roboflow dataset page and cite the creator and CC BY 4.0 license.
2. In the extracted export, show the train, validation, and test folders with their images and YOLO label text files.
3. Open `data.yaml` and explain that it names the class and image directories; each matching label file stores normalized box coordinates for that image.
4. Open `review_1_training.ipynb` in Jupyter and run its dataset inspection and training cells. `scripts/train_accurate_model.py` is the same reproducible training path used by the app setup.
5. Show `results.csv` for per-epoch training and validation metrics, then show the test-split validation output.
6. Load `best.pt` in the notebook and display a prediction on a held-out image. The `.pt` file is the trained model artifact; it is binary, so it is demonstrated by inference rather than opened as a spreadsheet.

The test split must stay held out during model tuning. The external project score should not be presented as our measured accuracy. We should report our own test metrics and test count error after training completes.

## Technical architecture

```mermaid
flowchart LR
    U[React upload interface] -->|multipart image or video| A[FastAPI /api/detect]
    A --> M[YOLOv8 Nano best.pt]
    M -->|image boxes| A
    M -->|per-frame boxes| T[IoU track association]
    T -->|unique IDs and annotated WebM| A
    A -->|count and preview| U
```

| Technology | Role | Why it fits | Alternatives |
| --- | --- | --- | --- |
| Python and PyTorch | Training and model runtime | Widely used computer-vision stack with CPU and CUDA support | TensorFlow, ONNX Runtime, OpenVINO |
| Ultralytics YOLOv8 Nano | Bag detector | Small model that supports the project’s YOLO labels and can train on the available machine | Larger YOLO variants for more capacity; Faster R-CNN for a two-stage detector; RF-DETR for transformer-based detection |
| OpenCV | Image decode, box rendering, and JPEG encoding | Keeps annotated preview generation in the API | Pillow for simpler image operations |
| FastAPI and Uvicorn | Inference HTTP service | Handles uploads and serves health and detection routes | Flask, Django REST Framework |
| React and Vite | Browser upload and results interface | Provides an interactive preview and simple local development | Plain HTML/JavaScript or other component frameworks |
| YOLO labels and YAML | Detection annotations and dataset configuration | Directly consumable by Ultralytics and easy to inspect | COCO JSON or Pascal VOC XML with conversion |

## Why the confidence slider is in the UI

The confidence threshold is the minimum detector score for showing a box. A low value can keep weak real bags but also adds false boxes; a high value removes weak false positives but can miss real bags. It is useful as an image-by-image control because lighting, distance, and overlap vary. The default is selected using the validation split, while the slider lets the operator adjust a difficult image and see the resulting count. It does not change model weights.

For this dataset, validation at confidence 0.35 and NMS IoU 0.45 had count MAE 2.66, with 263 exact counts across 433 images. At confidence 0.55 and IoU 0.45, validation count MAE rose to 4.76 and under-counting increased. The specific 10-bag example had one extra 52% detection at 0.35; moving that image’s slider to 0.55 removed the extra box. That example explains the per-image control, while the validation results explain why 0.55 is not the global default.

No choice guarantees better accuracy in every setting. Model variants should be compared using the same held-out split, and heavier models need more compute. A box detector counts annotated visible bags; heavily overlapped or hidden bags can still be missed. True instance segmentation would require polygon or mask labels for each bag.

## Current implementation status

- Image detection is configured for local YOLO weights at `runs/detect/outputs/yolo/accurate-model-v1/weights/best.pt`.
- The API health response reports whether that checkpoint exists.
- Validation threshold sweep selected confidence 0.35 and NMS IoU 0.45 (count MAE 2.66 and 263 exact counts on 433 validation images); these are current defaults. The UI exposes per-image confidence from 15% to 65%. On the 10-bag validation example that returned 11 detections at 35%, the extra box scored 52%, and a 55% threshold returned 10. Higher cutoffs increase missed bags across the validation set, so the UI lets the operator adjust the threshold for a particular image.
- Video detection and unique ID counting are connected. The annotated WebM includes track IDs and a running unique count. Tracks must appear in three frames to count and are retained across up to 45 missed frames. Longer occlusions can still create a second ID for a returning bag; overlapping sacks can also swap IDs.
- `run.md` contains the dataset setup and commands to train and launch the app.

## License and attribution

The selected dataset page lists CC BY 4.0. Keep attribution to the dataset creator with redistributed dataset materials and follow the license terms. The generic YOLO starting weights have their own Ultralytics licensing terms; review those terms for the intended distribution and use.
