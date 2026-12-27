# Godown Management System

React and FastAPI application for counting gunny bags in uploaded images and videos. Inference uses the bundled local YOLOv8 checkpoint; uploads are not sent to Roboflow.

## Run locally

Requirements: Python 3.10 or later and Node.js 18 or later.

1. In PowerShell at the project root, create/activate an environment and install the API packages:

   ```powershell
   py -3.10 -m venv .venv-yolo
   .\.venv-yolo\Scripts\Activate.ps1
   python -m pip install -r backend/requirements.txt
   ```

2. Start the API in that terminal:

   ```powershell
   uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

3. In a second terminal, start the web interface:

   ```powershell
   cd frontend
   npm install
   npm run dev -- --host 127.0.0.1
   ```

4. Open `http://127.0.0.1:5173/`. The API health endpoint is `http://127.0.0.1:8000/api/health`.

The default checkpoint is `models/gunny-bags-best.pt`. Override it with `GODOWN_MODEL_PATH` if needed. Confidence and NMS settings can be configured with `GODOWN_CONFIDENCE` and `GODOWN_NMS_IOU`.

## Training and data

Training scripts and Colab notebooks are included. The dataset and raw videos are excluded from this repository; obtain the Gunny Bags dataset export from [Roboflow](https://universe.roboflow.com/bhavesh-cackk/gunny-bags-ggndq) and follow [run.md](run.md). Dataset attribution/license details are in the dataset source and `README.dataset.txt` (CC BY 4.0).

The included model is the checkpoint produced by this project's training workflow. Counts can still miss or duplicate heavily occluded/overlapping bags. Video unique counts also depend on tracking continuity; validate results on representative footage before operational use.
