from __future__ import annotations

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def now_local_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def cosine_similarity(vec: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    if matrix.size == 0:
        return np.empty((0,), dtype=np.float32)
    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    matrix = np.asarray(matrix, dtype=np.float32)
    vec_norm = np.linalg.norm(vec)
    if vec_norm < 1e-12:
        return np.zeros((matrix.shape[0],), dtype=np.float32)
    mat_norms = np.linalg.norm(matrix, axis=1)
    denom = np.clip(mat_norms * vec_norm, 1e-12, None)
    return (matrix @ vec) / denom


def largest_face(faces: np.ndarray | None):
    if faces is None or len(faces) == 0:
        return None
    best_face = None
    best_value = -1.0
    for face in faces:
        area = float(face[2] * face[3])
        score = float(face[-1]) if len(face) > 14 else 0.0
        value = area + score * 100.0
        if value > best_value:
            best_face = face
            best_value = value
    return best_face


def format_identity(user_id: str, display_name: str) -> str:
    display_name = (display_name or "").strip()
    user_id = (user_id or "").strip()
    if not display_name or display_name == user_id:
        return user_id
    return f"{display_name} ({user_id})"


def parse_camera_backend(name: str | None):
    lookup = {
        "auto": None,
        "dshow": getattr(cv2, "CAP_DSHOW", None),
        "msmf": getattr(cv2, "CAP_MSMF", None),
        "v4l2": getattr(cv2, "CAP_V4L2", None),
        "ffmpeg": getattr(cv2, "CAP_FFMPEG", None),
        "gstreamer": getattr(cv2, "CAP_GSTREAMER", None),
    }
    return lookup.get((name or "auto").lower(), None)
