from __future__ import annotations

from attendance_system.face_engine import ensure_model_files


if __name__ == "__main__":
    paths = ensure_model_files(verbose=True)
    for name, path in paths.items():
        print(f"{name}: {path}")
