from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
TEMPLATE_DIR = PROJECT_ROOT / "templates"
STATIC_DIR = PROJECT_ROOT / "static"

EMBEDDINGS_PATH = DATA_DIR / "embeddings.pkl"
RUNTIME_BUNDLE_PATH = DATA_DIR / "runtime_bundle.pkl"
DATABASE_PATH = DATA_DIR / "attendance.db"
ATTENDANCE_EXPORT_PATH = DATA_DIR / "attendance_export.csv"

YUNET_MODEL_NAME = "face_detection_yunet_2023mar_int8bq.onnx"
SFACE_MODEL_NAME = "face_recognition_sface_2021dec_int8bq.onnx"

MODEL_SOURCES = {
    "yunet": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar_int8bq.onnx",
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar_int8bq.onnx?download=true",
    ],
    "sface": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec_int8bq.onnx",
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec_int8bq.onnx?download=true",
    ],
}

DETECTOR_MODEL_PATH = MODEL_DIR / YUNET_MODEL_NAME
RECOGNIZER_MODEL_PATH = MODEL_DIR / SFACE_MODEL_NAME

HOST = os.getenv("ATTENDANCE_HOST", "0.0.0.0")
PORT = int(os.getenv("ATTENDANCE_PORT", "5000"))

CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
CAMERA_WIDTH = int(os.getenv("CAMERA_WIDTH", "640"))
CAMERA_HEIGHT = int(os.getenv("CAMERA_HEIGHT", "480"))
CAMERA_BACKEND = os.getenv("CAMERA_BACKEND", "auto").lower()
PROCESS_EVERY_N_FRAMES = max(1, int(os.getenv("PROCESS_EVERY_N_FRAMES", "2")))
STREAM_JPEG_QUALITY = int(os.getenv("STREAM_JPEG_QUALITY", "85"))

DETECTION_INPUT_WIDTH = int(os.getenv("DETECTION_INPUT_WIDTH", "320"))
DETECTION_INPUT_HEIGHT = int(os.getenv("DETECTION_INPUT_HEIGHT", "320"))
DETECTION_SCORE_THRESHOLD = float(os.getenv("DETECTION_SCORE_THRESHOLD", "0.85"))
DETECTION_NMS_THRESHOLD = float(os.getenv("DETECTION_NMS_THRESHOLD", "0.3"))
DETECTION_TOP_K = int(os.getenv("DETECTION_TOP_K", "5000"))

DEFAULT_RECOGNITION_THRESHOLD = float(os.getenv("RECOGNITION_THRESHOLD", "0.363"))
RECENT_RECOGNITION_COOLDOWN_SECONDS = float(os.getenv("RECOGNITION_COOLDOWN_SECONDS", "10"))
REGISTRATION_SAMPLE_TARGET = int(os.getenv("REGISTRATION_SAMPLE_TARGET", "10"))
REGISTRATION_CAPTURE_INTERVAL_SECONDS = float(os.getenv("REGISTRATION_CAPTURE_INTERVAL_SECONDS", "0.5"))
REGISTRATION_DUPLICATE_SIMILARITY = float(os.getenv("REGISTRATION_DUPLICATE_SIMILARITY", "0.985"))

UNKNOWN_LABEL = "Unknown"
APP_TITLE = "Face Attendance System"

for path in (DATA_DIR, MODEL_DIR):
    path.mkdir(parents=True, exist_ok=True)
