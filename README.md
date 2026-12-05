# ML-Based Attendance System

A lightweight, real-time facial-recognition attendance system built with Flask and OpenCV.
It runs the same codebase on a Windows test machine and a Raspberry Pi 4B, recognizes faces
live from a webcam, and logs attendance to a local SQLite database once per person, per day.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?logo=flask&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Features

- Real-time recognition from a live webcam, viewable in the browser via an MJPEG stream.
- Live enrollment: register new people straight from the camera on the Register page,
  with no pre-built dataset required.
- Pretrained ONNX models: OpenCV YuNet (detection) and SFace (recognition), matched with
  cosine similarity over stored embeddings.
- Colab calibration phase: a lightweight PCA projection and threshold bundle is trained in
  Google Colab and imported into the app.
- SQLite attendance log with date/user filtering and one-click CSV export.
- Windows and Raspberry Pi parity: identical app, models, and data formats on both.

## How it works

```
   +---------------+     +-------------------+     +--------------------+
   | 1. Colab      | --> | 2. Import bundle  | --> | 3. Enroll users    |
   |    calibration|     |    into the app   |     |    live via webcam |
   +---------------+     +-------------------+     +---------+----------+
                                                             |
                              +------------------------------v---------+
                              | 4. Real-time cosine matching against   |
                              |    stored embeddings, attendance once  |
                              |    per user per day (SQLite)           |
                              +----------------------------------------+
```

1. Colab trains a small runtime calibration bundle (a compact projection model and a
   recommended cosine threshold). See [`docs/COLAB_PHASE1.md`](docs/COLAB_PHASE1.md).
2. The app imports that bundle (`import_runtime_bundle.py`).
3. You enroll people live from the webcam; their embeddings are saved to `data/embeddings.pkl`.
4. Live faces are matched against stored embeddings; recognized users are written to the
   SQLite attendance database once per day.

## Project structure

```
ml-attendance-system/
├── app.py                     # Flask runtime (Windows + Raspberry Pi)
├── download_models.py         # Downloads the YuNet + SFace ONNX models
├── import_runtime_bundle.py   # Imports the Colab-trained calibration bundle
├── import_embeddings.py       # Optionally imports an embeddings store
├── export_embeddings.py       # Exports embeddings for optional Colab refinement
├── export_attendance_csv.py   # Exports attendance history to CSV
├── reset_system.py            # Clears attendance/users/bundle (see options)
├── requirements.txt
├── .env.example               # Configurable environment variables
├── attendance_system/         # Core package
│   ├── face_engine.py         # Detection, recognition, model handling
│   ├── camera_service.py      # Camera capture + recognition/enrollment loop
│   ├── embeddings.py          # Embedding store
│   ├── runtime_bundle.py      # Colab calibration bundle loader
│   ├── storage.py             # SQLite attendance DB
│   ├── config.py              # Central configuration (env-driven)
│   └── utils.py
├── templates/                 # Flask/Jinja HTML (dashboard, register, history, users)
├── static/styles.css
├── models/                    # YuNet + SFace ONNX models (committed)
├── data/                      # Generated at runtime (git-ignored; see Privacy)
├── colab/                     # Colab calibration notebook
├── deploy/                    # systemd unit for Raspberry Pi
└── docs/                      # Setup & deployment guides
```

## Quickstart (Windows)

```bash
git clone https://github.com/Hemanth-Chilakala/ml-attendance-system.git
cd ml-attendance-system

python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt

# Models are committed to the repo. To (re)download them from OpenCV Zoo:
python download_models.py

# Import the calibration bundle trained in Colab (see docs/COLAB_PHASE1.md)
python import_runtime_bundle.py --source C:\path\to\runtime_bundle.pkl

python app.py
```

Then open `http://127.0.0.1:5000` and use the Register page to enroll people from the webcam.

Detailed steps: [`docs/WINDOWS_SETUP.md`](docs/WINDOWS_SETUP.md).

## Configuration

All settings are environment variables with sensible defaults (see
[`attendance_system/config.py`](attendance_system/config.py)). Copy
[`.env.example`](.env.example) to `.env` as a starting point. Common ones:

| Variable                     | Default | Description                                  |
| ---------------------------- | ------- | -------------------------------------------- |
| `ATTENDANCE_PORT`            | `5000`  | Web server port                              |
| `CAMERA_INDEX`               | `0`     | Webcam device index                          |
| `CAMERA_BACKEND`             | `auto`  | Use `v4l2` on Raspberry Pi / Linux           |
| `PROCESS_EVERY_N_FRAMES`     | `2`     | Skip frames to cut CPU load (e.g. `3` on Pi) |
| `RECOGNITION_THRESHOLD`      | `0.363` | Cosine match threshold                       |
| `REGISTRATION_SAMPLE_TARGET` | `10`    | Samples captured per enrollment              |

## Raspberry Pi deployment

The same project runs on a Raspberry Pi 4B. Copy the repo plus your generated
`data/runtime_bundle.pkl` and `data/embeddings.pkl` from the Windows machine, then run the app.
Recommended Pi tuning:

```bash
export CAMERA_BACKEND=v4l2
export PROCESS_EVERY_N_FRAMES=3
export CAMERA_WIDTH=640
export CAMERA_HEIGHT=480
```

Full guide: [`docs/RASPBERRY_PI_DEPLOYMENT.md`](docs/RASPBERRY_PI_DEPLOYMENT.md).
A sample systemd unit is in [`deploy/attendance_system.service`](deploy/attendance_system.service).

## Maintenance / reset

```bash
python reset_system.py --attendance-only --force   # clear attendance only
python reset_system.py --users-only --force        # clear enrolled users only
python reset_system.py --all --force               # clear attendance + users
python reset_system.py --factory-reset --force     # also drop the imported bundle
```

Export attendance history to CSV (also available from the web UI):

```bash
python export_attendance_csv.py
```

## Privacy

This repository deliberately does not include any personal data. The following are generated
locally at runtime and are git-ignored:

- `data/embeddings.pkl` - biometric face embeddings of enrolled people
- `data/attendance.db` - names and attendance records
- `data/runtime_bundle.pkl` - the imported Colab calibration bundle
- `data/*.csv` - attendance exports

They are recreated automatically when you import a bundle and enroll users. Never commit them.

## License

Released under the [MIT License](LICENSE).
