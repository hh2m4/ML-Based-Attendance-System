from __future__ import annotations

import threading
import time
from datetime import datetime

import cv2
import numpy as np

from . import config
from .face_engine import FaceEngine
from .storage import AttendanceDB
from .utils import cosine_similarity, format_identity, parse_camera_backend


class CameraRecognitionService:
    def __init__(self, face_engine: FaceEngine, db: AttendanceDB) -> None:
        self.face_engine = face_engine
        self.db = db
        self.lock = threading.RLock()
        self.running = False
        self.thread: threading.Thread | None = None
        self.cap = None
        self.latest_jpeg: bytes | None = None
        self.latest_results: list[dict] = []
        self.last_message = "Starting camera service..."
        self.frame_counter = 0
        self.last_seen_times: dict[str, float] = {}
        self.registration_state: dict = self._idle_registration_state()

    def _idle_registration_state(self) -> dict:
        return {
            "active": False,
            "status": "idle",
            "user_id": "",
            "display_name": "",
            "target": config.REGISTRATION_SAMPLE_TARGET,
            "captured": 0,
            "message": "Idle",
            "last_update": time.time(),
            "samples": [],
            "last_capture_time": 0.0,
        }

    def start(self) -> None:
        with self.lock:
            if self.running:
                return
            self.running = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def stop(self) -> None:
        with self.lock:
            self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2)
        self._release_camera()

    def _release_camera(self) -> None:
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None

    def _open_camera(self):
        backend = parse_camera_backend(config.CAMERA_BACKEND)
        if backend is None:
            cap = cv2.VideoCapture(config.CAMERA_INDEX)
        else:
            cap = cv2.VideoCapture(config.CAMERA_INDEX, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        return cap

    def _ensure_camera(self) -> bool:
        if self.cap is not None and self.cap.isOpened():
            return True
        self._release_camera()
        self.cap = self._open_camera()
        if self.cap is None or not self.cap.isOpened():
            self.last_message = "Camera not available. Connect a webcam and refresh."
            return False
        self.last_message = "Camera connected."
        return True

    def _loop(self) -> None:
        while True:
            with self.lock:
                if not self.running:
                    break

            if not self._ensure_camera():
                placeholder = self._build_placeholder_frame(self.last_message)
                self._set_latest_frame(placeholder)
                time.sleep(1.0)
                continue

            success, frame = self.cap.read()
            if not success or frame is None:
                self.last_message = "Could not read a frame from the camera. Retrying..."
                self._release_camera()
                time.sleep(0.5)
                continue

            frame = cv2.resize(frame, (config.CAMERA_WIDTH, config.CAMERA_HEIGHT))
            self.frame_counter += 1

            registration_active = self.registration_state.get("active", False)
            should_process = registration_active or (self.frame_counter % config.PROCESS_EVERY_N_FRAMES == 0)

            if registration_active:
                annotated_frame = self._handle_registration(frame)
            elif should_process:
                annotated_frame = self._handle_recognition(frame)
            else:
                annotated_frame = self._draw_results(frame.copy(), self.latest_results)
                self._draw_footer(annotated_frame, self.last_message)

            self._set_latest_frame(annotated_frame)
            time.sleep(0.01)

    def _set_latest_frame(self, frame: np.ndarray) -> None:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.STREAM_JPEG_QUALITY])
        if ok:
            self.latest_jpeg = encoded.tobytes()

    def _build_placeholder_frame(self, message: str) -> np.ndarray:
        frame = np.zeros((config.CAMERA_HEIGHT, config.CAMERA_WIDTH, 3), dtype=np.uint8)
        cv2.putText(frame, "Face Attendance System", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, message[:70], (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 2)
        return frame

    def _draw_footer(self, frame: np.ndarray, message: str) -> None:
        cv2.rectangle(frame, (0, config.CAMERA_HEIGHT - 40), (config.CAMERA_WIDTH, config.CAMERA_HEIGHT), (25, 25, 25), -1)
        cv2.putText(frame, message[:80], (10, config.CAMERA_HEIGHT - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

    def _handle_recognition(self, frame: np.ndarray) -> np.ndarray:
        results: list[dict] = []
        try:
            faces = self.face_engine.detect_faces(frame)
        except cv2.error as exc:
            self.last_message = f"Face detection error: {exc}"
            faces = None

        if faces is not None:
            for face in faces:
                x, y, w, h = [int(round(v)) for v in face[:4]]
                detection_score = float(face[-1]) if len(face) > 14 else 0.0
                try:
                    embedding = self.face_engine.extract_embedding(frame, face)
                    match = self.face_engine.recognize_embedding(embedding)
                except cv2.error:
                    continue

                attendance_marked_now = False
                identity_text = config.UNKNOWN_LABEL
                if match.matched:
                    attendance_marked_now = self._maybe_mark_attendance(match.user_id, match.display_name)
                    identity_text = format_identity(match.user_id, match.display_name)
                else:
                    self.last_message = "Unknown face detected."

                results.append(
                    {
                        "bbox": [x, y, w, h],
                        "user_id": match.user_id,
                        "display_name": match.display_name,
                        "label": identity_text,
                        "score": round(match.score, 3),
                        "matched": match.matched,
                        "detection_score": round(detection_score, 3),
                        "attendance_marked_now": attendance_marked_now,
                    }
                )

        if results:
            identities = ", ".join(result["label"] for result in results if result["matched"]) or "Unknown face(s) in frame"
            self.last_message = f"Recognition mode: {identities}"
        else:
            self.last_message = "Recognition mode: no face detected."

        self.latest_results = results
        annotated = self._draw_results(frame.copy(), results)
        self._draw_footer(annotated, self.last_message)
        return annotated

    def _maybe_mark_attendance(self, user_id: str, display_name: str) -> bool:
        now = time.time()
        last_seen = self.last_seen_times.get(user_id, 0.0)
        if now - last_seen < config.RECENT_RECOGNITION_COOLDOWN_SECONDS:
            return False
        self.last_seen_times[user_id] = now
        marked = self.db.mark_attendance(user_id, display_name, datetime.now())
        return marked

    def _handle_registration(self, frame: np.ndarray) -> np.ndarray:
        state = self.registration_state
        annotated = frame.copy()
        face, embedding = self.face_engine.extract_primary_embedding(frame)
        target = int(state.get("target", config.REGISTRATION_SAMPLE_TARGET))
        captured = len(state.get("samples", []))

        if face is not None:
            x, y, w, h = [int(round(v)) for v in face[:4]]
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 2)

        if embedding is None:
            state["message"] = "No face found. Center one face in the frame."
        else:
            current_time = time.time()
            enough_time = current_time - float(state.get("last_capture_time", 0.0)) >= config.REGISTRATION_CAPTURE_INTERVAL_SECONDS
            unique_enough = True
            samples = state.get("samples", [])
            if samples:
                sample_matrix = np.vstack([np.asarray(item, dtype=np.float32).reshape(1, -1) for item in samples])
                similarity = cosine_similarity(embedding, sample_matrix)
                unique_enough = bool(np.max(similarity) < config.REGISTRATION_DUPLICATE_SIMILARITY)
            if enough_time and unique_enough:
                samples.append(np.asarray(embedding, dtype=np.float32).reshape(-1))
                state["samples"] = samples
                state["last_capture_time"] = current_time
                captured = len(samples)
                state["captured"] = captured
                state["message"] = f"Captured sample {captured}/{target}. Move slightly between captures."
            elif not unique_enough:
                state["message"] = "Sample too similar to the previous one. Move slightly and hold still."
            else:
                state["message"] = f"Hold still. Capturing sample {captured + 1}/{target}..."

        if len(state.get("samples", [])) >= target:
            stored = self.face_engine.register_embeddings(
                state["user_id"],
                state["display_name"],
                state["samples"],
                source="webcam",
            )
            self.db.upsert_user(state["user_id"], state["display_name"])
            state["active"] = False
            state["status"] = "completed"
            state["captured"] = len(state["samples"])
            state["message"] = f"Registration complete. Stored {stored} embeddings for {state['display_name'] or state['user_id']}."
            self.last_message = state["message"]
        else:
            state["status"] = "running"
            self.last_message = state["message"]

        overlay = f"Registering {state['display_name'] or state['user_id']} | {len(state.get('samples', []))}/{target}"
        cv2.putText(annotated, overlay[:65], (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        self._draw_footer(annotated, state.get("message", "Registration mode"))
        self.latest_results = []
        return annotated

    def _draw_results(self, frame: np.ndarray, results: list[dict]) -> np.ndarray:
        for result in results:
            x, y, w, h = result["bbox"]
            color = (0, 200, 0) if result["matched"] else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            text = result["label"]
            score_text = f"{result['score']:.3f}"
            cv2.putText(frame, text[:32], (x, max(20, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, score_text, (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        return frame

    def get_jpeg_frame(self) -> bytes:
        if self.latest_jpeg is None:
            placeholder = self._build_placeholder_frame("Waiting for camera...")
            self._set_latest_frame(placeholder)
        return self.latest_jpeg or b""

    def start_registration(self, user_id: str, display_name: str, target: int | None = None) -> dict:
        user_id = str(user_id).strip()
        display_name = str(display_name or user_id).strip() or user_id
        if not user_id:
            raise ValueError("user_id is required.")
        with self.lock:
            if self.registration_state.get("active"):
                raise RuntimeError("Another registration is already in progress.")
            self.registration_state = {
                "active": True,
                "status": "running",
                "user_id": user_id,
                "display_name": display_name,
                "target": int(target or config.REGISTRATION_SAMPLE_TARGET),
                "captured": 0,
                "message": "Registration started. Face the camera.",
                "last_update": time.time(),
                "samples": [],
                "last_capture_time": 0.0,
            }
            self.last_message = self.registration_state["message"]
            return self.get_registration_status()

    def get_registration_status(self) -> dict:
        with self.lock:
            state = dict(self.registration_state)
        state["captured"] = len(state.get("samples", []))
        state.pop("samples", None)
        state.pop("last_capture_time", None)
        return state

    def get_status(self) -> dict:
        with self.lock:
            registration = self.get_registration_status()
            results = [dict(item) for item in self.latest_results]
        return {
            "camera_available": self.cap is not None and self.cap.isOpened(),
            "message": self.last_message,
            "mode": "registration" if registration.get("active") else "recognition",
            "registration": registration,
            "recognitions": results,
            "threshold": round(float(self.face_engine.threshold), 3),
            "registered_user_count": len(self.face_engine.user_summary()),
        }
