# Windows Setup

## Goal

Run the same Flask-based attendance system that will later run on Raspberry Pi.

This updated workflow does **not** require the original folder dataset.

## Steps

### 1. Copy the project folder

Put the whole project on your Windows machine.

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -U pip
pip install -r requirements.txt
```

### 4. Download ONNX models

```powershell
python download_models.py
```

### 5. Import the Colab runtime bundle

```powershell
python import_runtime_bundle.py --source C:\path\to\runtime_bundle.pkl
```

### 6. Start the application

```powershell
python app.py
```

Open `http://127.0.0.1:5000`.

### 7. Register users from the webcam

Open the **Register** page and capture 8 to 12 samples per user.

That live registration step now replaces the unreliable folder dataset as the main enrollment method.

## Optional Colab refinement later

After registering real users on Windows, you can export the local embedding store:

```powershell
python export_embeddings.py --output C:\path\to\embeddings.pkl
```

Then rerun the Colab notebook in `embedding_store` mode and import the updated bundle again.

## Webcam notes

If the webcam does not open correctly, try launching with a DirectShow backend:

```powershell
set CAMERA_BACKEND=dshow
python app.py
```

## Typical test workflow

1. Import the Colab runtime bundle.
2. Start the app.
3. Register one or two users.
4. Verify real-time recognition on the Dashboard.
5. Check History to verify one attendance row per day.
6. Export attendance CSV.
7. Once satisfied, copy the same project folder and `data/` files to Raspberry Pi.
