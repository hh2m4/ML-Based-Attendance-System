from __future__ import annotations

import shutil
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import config
from .embeddings import EmbeddingStore
from .runtime_bundle import RuntimeBundle
from .utils import largest_face


@dataclass
class MatchResult:
    user_id: str
    display_name: str
    score: float
    matched: bool


class ModelDownloadError(RuntimeError):
    pass


def _download_file(urls: list[str], destination: Path, verbose: bool = False) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    headers = {
        "User-Agent": "Mozilla/5.0",
    }

    for url in urls:
        try:
            temp_path = destination.with_suffix(destination.suffix + ".part")
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response, temp_path.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            if temp_path.stat().st_size < 10000:
                raise RuntimeError(f"Downloaded file is too small: {temp_path.stat().st_size} bytes")
            temp_path.replace(destination)
            if verbose:
                print(f"Downloaded {destination.name} from {url}")
            return url
        except Exception as exc:
            last_error = exc
            if verbose:
                print(f"Failed to download from {url}: {exc}")
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass
    raise ModelDownloadError(f"Could not download {destination.name}: {last_error}")


def ensure_model_files(verbose: bool = False) -> dict[str, Path]:
    if not config.DETECTOR_MODEL_PATH.exists():
        _download_file(config.MODEL_SOURCES["yunet"], config.DETECTOR_MODEL_PATH, verbose=verbose)
    if not config.RECOGNIZER_MODEL_PATH.exists():
        _download_file(config.MODEL_SOURCES["sface"], config.RECOGNIZER_MODEL_PATH, verbose=verbose)
    return {
        "detector": config.DETECTOR_MODEL_PATH,
        "recognizer": config.RECOGNIZER_MODEL_PATH,
    }


class FaceEngine:
    def __init__(self) -> None:
        ensure_model_files(verbose=False)
        self.runtime_bundle = RuntimeBundle(config.RUNTIME_BUNDLE_PATH)
        self.store = EmbeddingStore(config.EMBEDDINGS_PATH, config.DEFAULT_RECOGNITION_THRESHOLD)
        self.lock = threading.RLock()
        self.detector = cv2.FaceDetectorYN.create(
            str(config.DETECTOR_MODEL_PATH),
            "",
            (config.DETECTION_INPUT_WIDTH, config.DETECTION_INPUT_HEIGHT),
            config.DETECTION_SCORE_THRESHOLD,
            config.DETECTION_NMS_THRESHOLD,
            config.DETECTION_TOP_K,
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(config.RECOGNIZER_MODEL_PATH), "")
        self.refresh_embeddings()

    def _normalize_matrix(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return matrix.astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)

    def refresh_embeddings(self) -> None:
        with self.lock:
            self.runtime_bundle.load()
            self.store.load()
            raw_matrix, labels, names = self.store.get_matrix()
            self.raw_embeddings = raw_matrix
            if raw_matrix.size > 0:
                matrix = self.runtime_bundle.transform(raw_matrix)
                matrix = self._normalize_matrix(matrix)
            else:
                matrix = raw_matrix
            self.embeddings = matrix
            self.labels = labels
            self.names = names
            if matrix.size > 0:
                self.normalized_embeddings = matrix
            else:
                self.normalized_embeddings = np.empty((0, 0), dtype=np.float32)

    @property
    def threshold(self) -> float:
        return self.store.get_threshold(bundle_threshold=self.runtime_bundle.threshold)

    def set_threshold(self, threshold: float) -> None:
        self.store.set_threshold(float(threshold))

    def detect_faces(self, image: np.ndarray) -> np.ndarray | None:
        height, width = image.shape[:2]
        self.detector.setInputSize((int(width), int(height)))
        _status, faces = self.detector.detect(image)
        return faces

    def detect_primary_face(self, image: np.ndarray):
        faces = self.detect_faces(image)
        return largest_face(faces)

    def extract_embedding(self, image: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(image, face)
        feature = self.recognizer.feature(aligned)
        return np.asarray(feature, dtype=np.float32).reshape(-1)

    def extract_primary_embedding(self, image: np.ndarray):
        face = self.detect_primary_face(image)
        if face is None:
            return None, None
        try:
            embedding = self.extract_embedding(image, face)
        except cv2.error:
            return None, None
        return face, embedding

    def recognize_embedding(self, embedding: np.ndarray) -> MatchResult:
        with self.lock:
            if self.normalized_embeddings.size == 0:
                return MatchResult(config.UNKNOWN_LABEL, config.UNKNOWN_LABEL, 0.0, False)

            probe = np.asarray(embedding, dtype=np.float32).reshape(-1)
            probe = self.runtime_bundle.transform(probe)
            probe_norm = np.linalg.norm(probe)
            if probe_norm < 1e-12:
                return MatchResult(config.UNKNOWN_LABEL, config.UNKNOWN_LABEL, 0.0, False)
            probe = probe / probe_norm
            similarities = self.normalized_embeddings @ probe

            best_per_label: dict[str, float] = {}
            for index, label in enumerate(self.labels):
                score = float(similarities[index])
                current = best_per_label.get(label)
                if current is None or score > current:
                    best_per_label[label] = score

            if not best_per_label:
                return MatchResult(config.UNKNOWN_LABEL, config.UNKNOWN_LABEL, 0.0, False)

            best_user_id, best_score = max(best_per_label.items(), key=lambda item: item[1])
            matched = best_score >= self.threshold
            if not matched:
                return MatchResult(config.UNKNOWN_LABEL, config.UNKNOWN_LABEL, best_score, False)

            return MatchResult(
                user_id=best_user_id,
                display_name=self.names.get(best_user_id, best_user_id),
                score=best_score,
                matched=True,
            )

    def register_embeddings(
        self,
        user_id: str,
        display_name: str,
        embeddings: list[np.ndarray],
        source: str = "webcam",
    ) -> int:
        with self.lock:
            count = self.store.add_embeddings(user_id, display_name, embeddings, source=source)
            self.refresh_embeddings()
            return count

    def user_summary(self) -> list[dict]:
        return self.store.user_summary()

    def metadata(self) -> dict:
        return {
            **self.store.metadata(),
            "runtime_bundle": self.runtime_bundle.metadata_summary(),
        }
