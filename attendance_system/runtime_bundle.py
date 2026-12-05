from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from . import config


class RuntimeBundle:
    def __init__(self, path: Path | str = config.RUNTIME_BUNDLE_PATH) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = {}
        self.load()

    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            self.data = {}
            return self.data

        with self.path.open("rb") as handle:
            incoming = pickle.load(handle)

        if not isinstance(incoming, dict):
            raise ValueError("Runtime bundle is not a dictionary.")

        incoming.setdefault("meta", {})
        incoming.setdefault("preprocess", {})
        incoming.setdefault("recognition", {})
        self.data = incoming
        return self.data

    @property
    def enabled(self) -> bool:
        return bool(self.data)

    @property
    def threshold(self) -> float | None:
        value = self.data.get("recognition", {}).get("cosine_threshold")
        return float(value) if value is not None else None

    def _normalize_rows(self, matrix: np.ndarray) -> np.ndarray:
        if matrix.size == 0:
            return matrix.astype(np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)

    def _transform_matrix(self, matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("Expected a 2D matrix.")
        if matrix.size == 0 or not self.enabled:
            return matrix.astype(np.float32)

        preprocess = self.data.get("preprocess", {})
        if preprocess.get("input_normalize", False):
            matrix = self._normalize_rows(matrix)

        mean = preprocess.get("mean")
        components = preprocess.get("components")
        if mean is not None and components is not None:
            mean = np.asarray(mean, dtype=np.float32).reshape(1, -1)
            components = np.asarray(components, dtype=np.float32)
            if components.ndim != 2:
                raise ValueError("Bundle components must be a 2D matrix.")
            input_dim = int(components.shape[1])
            if matrix.shape[1] == input_dim and mean.shape[1] == input_dim:
                matrix = matrix - mean
                matrix = matrix @ components.T

        return np.asarray(matrix, dtype=np.float32)

    def transform(self, features: np.ndarray) -> np.ndarray:
        array = np.asarray(features, dtype=np.float32)
        if array.ndim == 1:
            transformed = self._transform_matrix(array.reshape(1, -1))
            return transformed.reshape(-1)
        return self._transform_matrix(array)

    def metadata_summary(self) -> dict[str, Any]:
        if not self.enabled:
            return {
                "loaded": False,
                "path": str(self.path),
                "source": "none",
                "feature_dim": 128,
            }

        preprocess = self.data.get("preprocess", {})
        components = preprocess.get("components")
        feature_dim = 128
        if components is not None:
            components = np.asarray(components)
            if components.ndim == 2:
                feature_dim = int(components.shape[0])

        meta = self.data.get("meta", {})
        return {
            "loaded": True,
            "path": str(self.path),
            "source": str(meta.get("source_mode", meta.get("trained_on", "unknown"))),
            "feature_dim": feature_dim,
            "created_at": str(meta.get("created_at", "")),
            "notes": str(meta.get("notes", "")),
        }
