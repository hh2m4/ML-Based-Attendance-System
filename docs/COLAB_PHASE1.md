# Colab Phase 1: Bootstrap and Calibration

## Why this phase changed

Your original dataset produced far too few valid embeddings, so the project now treats the dataset as **optional**.

The Colab notebook is still required, but its role is different:

- it **trains a lightweight runtime calibration bundle**
- it **does not train a deep face model from scratch**
- it can work even when your folder dataset is unusable

## Notebook outputs

The notebook writes these files to Google Drive:

- `runtime_bundle.pkl` - the trained calibration bundle used by Windows and Raspberry Pi
- `runtime_config.json` - human-readable summary of the bundle
- `calibration_report.csv` - threshold and sample report
- `empty_embeddings.pkl` - optional empty store for a clean start

## Supported notebook modes

### 1. `public_lfw` (recommended)
Use a small public calibration set to train a generic PCA projection and threshold bundle.

Use this when:
- your personal dataset is broken
- you want a clean starter bundle
- you plan to enroll users through the webcam app

### 2. `embedding_store`
Use an exported `embeddings.pkl` file from the Windows app.

Use this when:
- you have already enrolled real users on Windows
- you want to refine the threshold based on your actual faces

### 3. `clean_folder_dataset`
Use a small, manually cleaned folder dataset.

Use this only if you later prepare a much cleaner dataset than the one that failed.

## Recommended real workflow

1. Run the notebook in `public_lfw` mode.
2. Import `runtime_bundle.pkl` into the Windows app.
3. Register users live from the webcam.
4. Optionally export `embeddings.pkl` and rerun the notebook in `embedding_store` mode.
5. Copy the resulting `data/` files to Raspberry Pi.
