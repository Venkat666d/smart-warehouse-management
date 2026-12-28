# Godown Management System

Open source web application for detecting and counting gunny bags in images and videos. It uses React + Vite for the interface, FastAPI for the local API, Ultralytics YOLOv8 for detections, and OpenCV for video processing. The trained model is included, so image and video inference can run without a Roboflow API key or a dataset download. Uploaded media is processed locally by the backend.

## Features

- Upload JPG, PNG, WebP, MP4, AVI, or MOV files.
- View image detections with bounding boxes and adjust the confidence threshold.
- Process videos frame by frame, render a downloadable annotated WebM, and estimate unique bag tracks.
- Train and evaluate the detector with the included scripts or the Google Colab notebooks.

## Run the application on Windows

Install Python 3.10+ and Node.js 18+ first. Open two PowerShell terminals in the cloned project folder.

### Terminal 1: start the FastAPI backend

```powershell
py -3.10 -m venv .venv-yolo
.\.venv-yolo\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Check that `http://127.0.0.1:8000/api/health` reports `"model_available": true`.

### Terminal 2: start the React web interface

```powershell
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

Open `http://127.0.0.1:5173/`, select an image or video, and click **Detect bags**. Keep both terminals running while using the app. To stop a server, press `Ctrl+C` in its terminal.

## Model and settings

The default trained checkpoint is `models/gunny-bags-best.pt`. To select another checkpoint, set the `GODOWN_MODEL_PATH` environment variable before starting the backend. Optional settings are `GODOWN_CONFIDENCE` (default `0.35`), `GODOWN_NMS_IOU` (default `0.45`), and `GODOWN_IMAGE_SIZE` (default `640`).

The confidence setting is the detector's minimum score for keeping a candidate box. Lower values can recover faint or partly hidden bags while increasing false detections; higher values can suppress false detections while missing harder bags. Tune it against a labelled validation set for the intended footage.

Video inference runs detections on successive frames and associates boxes with a lightweight IoU tracker. Its unique count is an estimate: occlusion, camera motion, missed detections, and track switches can split or merge bag IDs. It is not a guarantee of a physical inventory count.

## Dataset and training

Training code, a review notebook, and a Colab notebook are in this repository. Download `smart-warehouse-project-data-v1.zip` from the public [Project data v1 release](https://github.com/Venkat666d/smart-warehouse-management/releases/tag/project-data-v1), then extract it into the project root while preserving its folders. The archive contains dataset files and their attribution/license records; it does not contain the downloaded sample videos.

The completed `accurate-model-v1` run artifacts are included under `training_results/accurate-model-v1/`. Open `results.csv` to inspect epoch-by-epoch training and validation metrics, `threshold_benchmark.csv` for confidence/NMS evaluation, and the plots and validation previews for the corresponding visual evidence. The application checkpoint is also provided separately in `models/` for simpler inference setup.

For detailed extraction, training, evaluation, and Colab steps, see [run.md](run.md). See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) for dataset sources, license notes, and attribution guidance. Keep the included attribution files when sharing those datasets.

## Repository layout

```text
backend/       FastAPI endpoints and Python dependencies
frontend/      React + Vite interface
models/        Trained YOLOv8 weights used by the application
scripts/       Dataset preparation, training, and evaluation utilities
training_results/ Completed run metrics, plots, and checkpoint files
*.ipynb        Training/review notebooks for Jupyter and Google Colab
DATASET_ATTRIBUTION.md  Dataset sources and license notes
run.md         Detailed project paths and commands
```

Raw downloaded videos and Python virtual environments are not published. Use media that you have permission to process and share.
