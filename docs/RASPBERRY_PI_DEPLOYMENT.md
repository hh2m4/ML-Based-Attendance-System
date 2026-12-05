# Raspberry Pi 4B Deployment Guide

## Main idea

You are still not switching implementations.

Windows and Raspberry Pi run the **same app**, the **same ONNX models**, the **same embeddings format**, and the **same attendance database logic**.

## New recommended flow

1. Run Colab and generate `runtime_bundle.pkl`.
2. Test the app on Windows.
3. Register real users from the webcam on Windows.
4. Copy the project to Raspberry Pi together with the populated `data/` folder.

## Recommended setup

- Raspberry Pi 4B
- Raspberry Pi OS 64-bit
- Python 3.11 or newer
- USB webcam or Pi camera exposed as a standard video device

## Steps

### 1. Copy the project to the Pi

Use Git, SCP, or a USB drive.

### 2. Copy the data folder from Windows

Copy these files if available:

- `data/runtime_bundle.pkl`
- `data/embeddings.pkl`
- `data/attendance.db` (optional)

If you prefer, you can also register users directly on the Pi, but testing enrollment on Windows is usually easier.

### 3. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -U pip
pip install -r requirements.txt
```

### 5. Download the ONNX models

```bash
python download_models.py
```

### 6. Apply Pi-friendly runtime settings

```bash
export CAMERA_BACKEND=v4l2
export PROCESS_EVERY_N_FRAMES=3
export CAMERA_WIDTH=640
export CAMERA_HEIGHT=480
```

### 7. Start the app

```bash
python app.py
```

## Performance tips

- Keep webcam resolution at `640x480` for smoother CPU-only inference.
- Process every 2nd or 3rd frame if you need more responsiveness.
- During registration, keep only one face in frame.
- Use decent front lighting to reduce false unknowns.
- If latency is still high, increase `PROCESS_EVERY_N_FRAMES` to `4`.

## Auto-start with systemd

Edit `deploy/attendance_system.service` so `WorkingDirectory`, `ExecStart`, and `User` match your Pi setup.

Then:

```bash
sudo cp deploy/attendance_system.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable attendance_system.service
sudo systemctl start attendance_system.service
sudo systemctl status attendance_system.service
```

## Access from another device

Open:

```text
http://<pi-ip>:5000
```

## Important note

The Raspberry Pi runtime does not need the original folder dataset.

It only needs:
- the shared project code
- the imported Colab runtime bundle
- the user embeddings captured through the same app
