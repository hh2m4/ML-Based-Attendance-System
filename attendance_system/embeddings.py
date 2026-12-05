from __future__ import annotations

import pickle
import threading
from pathlib import Path
from typing import Iterable

import numpy as np

from . import config
from .utils import now_local_iso


class EmbeddingStore:
    def __init__(
        self,
        path: Path | str = config.EMBEDDINGS_PATH,
        default_threshold: float = config.DEFAULT_RECOGNITION_THRESHOLD,
    ) -> None:
        self.path = Path(path)
        self.default_threshold = float(default_threshold)
        self.lock = threading.RLock()
        self.data = self._empty_store()
        self.load()

    def _empty_store(self) -> dict:
        timestamp = now_local_iso()
        return {
            "meta": {
                "version": 2,
                "metric": "cosine",
                "recognition_threshold": self.default_threshold,
                "threshold_source": "default",
                "created_at": timestamp,
                "updated_at": timestamp,
                "detector_model": config.YUNET_MODEL_NAME,
                "recognizer_model": config.SFACE_MODEL_NAME,
            },
            "records": [],
        }

    def load(self) -> dict:
        with self.lock:
            if not self.path.exists():
                self.data = self._empty_store()
                return self.data

            with self.path.open("rb") as handle:
                self.data = pickle.load(handle)

            if not isinstance(self.data, dict):
                raise ValueError("Invalid embedding file format.")

            self.data.setdefault("meta", {})
            self.data.setdefault("records", [])
            self.data["meta"].setdefault("version", 2)
            self.data["meta"].setdefault("metric", "cosine")
            self.data["meta"].setdefault("recognition_threshold", self.default_threshold)
            if "threshold_source" not in self.data["meta"]:
                self.data["meta"]["threshold_source"] = "store" if self.data.get("records") else "default"
            self.data["meta"].setdefault("created_at", now_local_iso())
            self.data["meta"]["updated_at"] = now_local_iso()
            self.data["meta"].setdefault("detector_model", config.YUNET_MODEL_NAME)
            self.data["meta"].setdefault("recognizer_model", config.SFACE_MODEL_NAME)
            return self.data

    def save(self) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.data.setdefault("meta", {})["updated_at"] = now_local_iso()
            with self.path.open("wb") as handle:
                pickle.dump(self.data, handle)

    def clear(self) -> None:
        with self.lock:
            self.data = self._empty_store()
            self.save()

    def get_threshold(self, bundle_threshold: float | None = None) -> float:
        with self.lock:
            meta = self.data.get("meta", {})
            threshold_source = str(meta.get("threshold_source", "default"))
            if bundle_threshold is not None and threshold_source in {"default", "runtime_bundle"}:
                return float(bundle_threshold)
            return float(meta.get("recognition_threshold", self.default_threshold))

    def set_threshold(self, threshold: float) -> None:
        with self.lock:
            meta = self.data.setdefault("meta", {})
            meta["recognition_threshold"] = float(threshold)
            meta["threshold_source"] = "manual"
            self.save()

    def add_embeddings(
        self,
        user_id: str,
        display_name: str,
        embeddings: Iterable[np.ndarray],
        source: str = "webcam",
        image_paths: Iterable[str] | None = None,
    ) -> int:
        user_id = str(user_id).strip()
        display_name = str(display_name or user_id).strip() or user_id
        if not user_id:
            raise ValueError("user_id cannot be empty.")

        image_paths_list = list(image_paths or [])
        records = []
        for index, embedding in enumerate(embeddings):
            array = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if array.size == 0:
                continue
            records.append(
                {
                    "user_id": user_id,
                    "display_name": display_name,
                    "embedding": array,
                    "source": source,
                    "image_path": image_paths_list[index] if index < len(image_paths_list) else "",
                    "created_at": now_local_iso(),
                }
            )

        if not records:
            raise ValueError("No embeddings to store.")

        with self.lock:
            self.data.setdefault("records", []).extend(records)
            self.save()
        return len(records)

    def replace_with(self, source_path: Path | str) -> None:
        source_path = Path(source_path)
        with source_path.open("rb") as handle:
            incoming = pickle.load(handle)
        if not isinstance(incoming, dict) or "records" not in incoming:
            raise ValueError("Source embedding file is not in expected format.")
        with self.lock:
            self.data = incoming
            self.data.setdefault("meta", {})
            self.data["meta"].setdefault("threshold_source", "store" if self.data.get("records") else "default")
            self.data["meta"]["updated_at"] = now_local_iso()
            self.save()

    def merge_from(self, source_path: Path | str) -> int:
        source_path = Path(source_path)
        with source_path.open("rb") as handle:
            incoming = pickle.load(handle)
        if not isinstance(incoming, dict) or "records" not in incoming:
            raise ValueError("Source embedding file is not in expected format.")

        added = 0
        with self.lock:
            self.data.setdefault("records", [])
            for record in incoming.get("records", []):
                self.data["records"].append(record)
                added += 1
            incoming_threshold = incoming.get("meta", {}).get("recognition_threshold")
            if incoming_threshold is not None:
                self.data.setdefault("meta", {})["recognition_threshold"] = float(incoming_threshold)
                self.data["meta"]["threshold_source"] = str(
                    incoming.get("meta", {}).get("threshold_source", "store")
                )
            self.save()
        return added

    def get_matrix(self):
        with self.lock:
            records = list(self.data.get("records", []))
        if not records:
            return np.empty((0, 0), dtype=np.float32), [], {}
        matrix = np.vstack(
            [np.asarray(record["embedding"], dtype=np.float32).reshape(1, -1) for record in records]
        ).astype(np.float32)
        labels = [str(record["user_id"]) for record in records]
        names = {
            str(record["user_id"]): str(record.get("display_name") or record["user_id"])
            for record in records
        }
        return matrix, labels, names

    def user_summary(self) -> list[dict]:
        summary = {}
        with self.lock:
            for record in self.data.get("records", []):
                user_id = str(record["user_id"])
                display_name = str(record.get("display_name") or user_id)
                entry = summary.setdefault(
                    user_id,
                    {
                        "user_id": user_id,
                        "display_name": display_name,
                        "sample_count": 0,
                    },
                )
                entry["display_name"] = display_name
                entry["sample_count"] += 1
        return sorted(summary.values(), key=lambda item: item["user_id"])

    def metadata(self) -> dict:
        with self.lock:
            return dict(self.data.get("meta", {}))

    def record_count(self) -> int:
        with self.lock:
            return len(self.data.get("records", []))
