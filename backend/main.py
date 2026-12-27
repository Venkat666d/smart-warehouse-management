from __future__ import annotations

import base64
import os
import tempfile
import time
import uuid
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool
from ultralytics import YOLO

MAX_UPLOAD = 500 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
VIDEO_TYPES = {"video/mp4", "video/x-msvideo", "video/quicktime"}
DETECTION_CONFIDENCE = float(os.getenv("GODOWN_CONFIDENCE", "0.35"))
DETECTION_NMS_IOU = float(os.getenv("GODOWN_NMS_IOU", "0.45"))
INFERENCE_IMAGE_SIZE = int(os.getenv("GODOWN_IMAGE_SIZE", "640"))
TRACK_MAX_AGE = 45  # keep a track across up to 1.5 seconds of missed detections at 30 FPS
TRACK_MIN_HITS = 3  # do not include one- or two-frame false detections in the unique count
TRACK_MATCH_IOU = 0.25
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = Path(tempfile.gettempdir()) / "godown-processed"
MODEL_PATH = Path(os.getenv(
    "GODOWN_MODEL_PATH",
    str(PROJECT_ROOT / "models/gunny-bags-best.pt"),
)).expanduser()
if not MODEL_PATH.is_absolute():
    MODEL_PATH = (PROJECT_ROOT / MODEL_PATH).resolve()

app = FastAPI(title="Godown Management System", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def load_model(model_path: str) -> YOLO:
    return YOLO(model_path)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "provider": "local-ultralytics",
        "model_path": str(MODEL_PATH),
        "model_available": MODEL_PATH.is_file(),
        "confidence": DETECTION_CONFIDENCE,
        "nms_iou": DETECTION_NMS_IOU,
        "image_size": INFERENCE_IMAGE_SIZE,
        "video_tracking": True,
    }


@app.on_event("startup")
def clean_old_video_results():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    expire_before = time.time() - 24 * 60 * 60
    for path in (*PROCESSED_DIR.glob("*.mp4"), *PROCESSED_DIR.glob("*.webm")):
        try:
            if path.stat().st_mtime < expire_before:
                path.unlink()
        except OSError:
            pass


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    left = max(float(box_a[0]), float(box_b[0]))
    top = max(float(box_a[1]), float(box_b[1]))
    right = min(float(box_a[2]), float(box_b[2]))
    bottom = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    return intersection / (area_a + area_b - intersection + 1e-9)


def process_video(source: Path, output: Path, confidence: float, nms_iou: float) -> tuple[int, int]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise ValueError("This video could not be opened.")
    fps = capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    if not np.isfinite(fps) or fps < 1 or fps > 120:
        fps = 25.0

    model = YOLO(str(MODEL_PATH))
    writer = None
    tracks: dict[int, tuple[np.ndarray, int, int]] = {}
    confirmed_ids: set[int] = set()
    next_track_id = 1
    frame_count = 0
    try:
        video = cv2.VideoCapture(str(source))
        if not video.isOpened():
            raise ValueError("This video could not be opened.")
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                result = model.predict(
                    source=frame,
                    conf=confidence,
                    iou=nms_iou,
                    imgsz=INFERENCE_IMAGE_SIZE,
                    verbose=False,
                )[0]
                frame_count += 1
                detections = result.boxes
                boxes = detections.xyxy.cpu().numpy() if detections is not None and len(detections) else np.empty((0, 4))
                scores = detections.conf.cpu().numpy() if detections is not None and len(detections) else np.empty((0,))
                matches = []
                for detection_index, box in enumerate(boxes):
                    for track_id, (previous_box, last_seen, _) in tracks.items():
                        if frame_count - last_seen <= TRACK_MAX_AGE:
                            overlap = box_iou(box, previous_box)
                            if overlap >= TRACK_MATCH_IOU:
                                matches.append((overlap, detection_index, track_id))
                matches.sort(reverse=True)
                assigned_detections: set[int] = set()
                assigned_tracks: set[int] = set()
                detection_ids: dict[int, int] = {}
                for _, detection_index, track_id in matches:
                    if detection_index in assigned_detections or track_id in assigned_tracks:
                        continue
                    assigned_detections.add(detection_index)
                    assigned_tracks.add(track_id)
                    detection_ids[detection_index] = track_id
                    hits = tracks[track_id][2] + 1
                    tracks[track_id] = (boxes[detection_index].copy(), frame_count, hits)
                    if hits >= TRACK_MIN_HITS:
                        confirmed_ids.add(track_id)
                for detection_index, box in enumerate(boxes):
                    if detection_index not in detection_ids:
                        detection_ids[detection_index] = next_track_id
                        tracks[next_track_id] = (box.copy(), frame_count, 1)
                        next_track_id += 1
                tracks = {
                    track_id: track
                    for track_id, track in tracks.items()
                    if frame_count - track[1] <= TRACK_MAX_AGE
                }

                height, width = frame.shape[:2]
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(output), cv2.VideoWriter_fourcc(*"VP80"), fps, (width, height)
                    )
                    if not writer.isOpened():
                        raise ValueError("Could not create the annotated MP4 video.")
                annotated = frame.copy()
                for detection_index, box in enumerate(boxes):
                    x1, y1, x2, y2 = (int(round(float(value))) for value in box)
                    track_id = detection_ids[detection_index]
                    score = float(scores[detection_index])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 80, 0), 2)
                    label = f"Bag #{track_id} {score:.0%}"
                    (label_width, label_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    label_top = max(0, y1 - label_height - baseline - 5)
                    cv2.rectangle(annotated, (x1, label_top), (min(width - 1, x1 + label_width + 8), y1), (255, 80, 0), -1)
                    cv2.putText(annotated, label, (x1 + 4, max(label_height, y1 - baseline - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.rectangle(annotated, (12, 12), (260, 48), (24, 42, 34), -1)
                cv2.putText(
                    annotated,
                    f"Unique bags: {len(confirmed_ids)}",
                    (22, 37),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                writer.write(annotated)
        finally:
            video.release()
    finally:
        if writer is not None:
            writer.release()
    if frame_count == 0 or not output.is_file() or output.stat().st_size == 0:
        raise ValueError("No frames could be processed from this video.")
    return len(confirmed_ids), frame_count


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Form(default=DETECTION_CONFIDENCE, ge=0.05, le=0.95),
    nms_iou: float = Form(default=DETECTION_NMS_IOU, ge=0.10, le=0.95),
):
    content_type = (file.content_type or "").lower()
    if content_type in VIDEO_TYPES:
        if not MODEL_PATH.is_file():
            raise HTTPException(503, "The local trained bag model is not available.")
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        result_id = uuid.uuid4().hex
        suffix = Path(file.filename or "video.mp4").suffix.lower()
        if suffix not in {".mp4", ".avi", ".mov", ".m4v"}:
            suffix = ".mp4"
        source = PROCESSED_DIR / f"{result_id}-source{suffix}"
        output = PROCESSED_DIR / f"{result_id}.webm"
        size = 0
        started = time.perf_counter()
        try:
            with source.open("wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "The upload exceeds the 500 MB limit.")
                    handle.write(chunk)
            if size == 0:
                raise HTTPException(400, "The uploaded video is empty.")
            try:
                unique_count, frame_count = await run_in_threadpool(
                    process_video, source, output, confidence, nms_iou
                )
            except Exception as exc:
                raise HTTPException(500, f"Video detection failed: {exc}") from exc
            return {
                "count": unique_count,
                "processing_ms": round((time.perf_counter() - started) * 1000),
                "frames_processed": frame_count,
                "confidence_threshold": confidence,
                "nms_iou": nms_iou,
                "annotated_video_url": f"/api/results/{result_id}",
            }
        finally:
            try:
                source.unlink(missing_ok=True)
            except OSError:
                pass
    if content_type not in IMAGE_TYPES:
        raise HTTPException(415, "Choose a JPG, PNG, or WebP image.")
    data = await file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "The upload exceeds the 500 MB limit.")
    if not MODEL_PATH.is_file():
        raise HTTPException(
            503,
            "The local trained model is not available yet. Add the Gunny Bags YOLOv8 export under sack_detection/accurate_model, train it, then restart the API.",
        )

    started = time.perf_counter()
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "This image could not be decoded.")
    try:
        result = load_model(str(MODEL_PATH)).predict(
            source=image,
            conf=confidence,
            iou=nms_iou,
            imgsz=INFERENCE_IMAGE_SIZE,
            verbose=False,
        )[0]
        source_height, source_width = image.shape[:2]
        annotated = image.copy()
        font_scale = max(0.45, min(0.65, image.shape[1] / 1200))
        boxes = []
        if result.boxes is not None:
            for detection in result.boxes:
                x1, y1, x2, y2 = (int(round(float(value))) for value in detection.xyxy[0].tolist())
                x1 = max(0, min(source_width - 1, x1))
                y1 = max(0, min(source_height - 1, y1))
                x2 = max(0, min(source_width - 1, x2))
                y2 = max(0, min(source_height - 1, y2))
                confidence = float(detection.conf[0])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 80, 0), 2)
                label = f"Bag {confidence:.0%}"
                (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
                label_top = max(0, y1 - text_height - baseline - 5)
                label_right = min(annotated.shape[1] - 1, x1 + text_width + 8)
                cv2.rectangle(annotated, (x1, label_top), (label_right, y1), (255, 80, 0), -1)
                cv2.putText(annotated, label, (x1 + 4, max(text_height, y1 - baseline - 3)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
                boxes.append({"xyxy": [x1, y1, x2, y2], "confidence": round(confidence, 4)})
        ok, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise HTTPException(500, "Could not encode the annotated image.")
        return {
            "count": len(boxes),
            "processing_ms": round((time.perf_counter() - started) * 1000),
            "confidence_threshold": confidence,
            "nms_iou": nms_iou,
            "boxes": boxes,
            "annotated_image": base64.b64encode(encoded).decode("ascii"),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, f"Local detection failed: {exc}") from exc


@app.get("/api/results/{result_id}")
def get_video_result(result_id: str):
    try:
        safe_id = uuid.UUID(hex=result_id).hex
    except ValueError as exc:
        raise HTTPException(404, "Processed video not found.") from exc
    path = PROCESSED_DIR / f"{safe_id}.webm"
    if not path.is_file():
        raise HTTPException(404, "Processed video not found or expired.")
    return FileResponse(
        path,
        media_type="video/webm",
        filename="godown-annotated.webm",
        content_disposition_type="inline",
    )
