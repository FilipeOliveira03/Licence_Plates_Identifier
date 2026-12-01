# License Plate Identifier

A small web app and API that detects license plates in images and reads the text on them. You drop an image into the page (or send it to the API), and it returns the annotated image along with the plate numbers and confidence scores.

https://github.com/user-attachments/assets/28106e09-98e8-414e-b4c6-85e3822b2392

## What was built

The project started with a few local scripts to download a dataset and test different OCR approaches, and was then wrapped into a FastAPI service with a simple frontend and a Docker setup:

- **Detection & OCR**: Uses a pretrained YOLO model (`yasirfaizahmed/license-plate-object-detection`) to find plates in the image, crops and scales each plate, and runs `fast-plate-ocr` (`cct-s-v2-global-model`) to read the characters. Uses CUDA if a GPU is available, otherwise falls back to CPU.
- **Image annotation**: Draws a red box with a white outline around each plate so it stays visible even on red cars, and picks black or white label backgrounds automatically depending on how bright the area behind the text is. If a plate is found but can't be read, it labels it as `Can't detect`.
- **API & Web UI**: A FastAPI backend (`pipeline/main.py`) that validates uploads (JPEG, PNG, or WebP up to 10 MB), resizes huge images down to 1920px max, and serves a single-page dark-mode frontend (`pipeline/static/index.html`) with drag-and-drop upload and a results table.
- **Docker**: A `Dockerfile` built on `python:3.12-slim` so anyone can run the app without setting up Python dependencies manually.
- **Local testing scripts**: The `dataset/` and `model/` folders contain the earlier scripts used to download the `ntnxx2/license_plate_roboflow` dataset and test the pipeline on local images with `matplotlib`. They aren't needed to run the app.

## How to run it

First, clone the repo:

```bash
git clone https://github.com/FilipeOliveira03/Licence_Plates_Identifier.git
cd Licence_Plates_Identifier
```

### Option 1: Docker

```bash
docker build -t licence-plates-identifier .
docker run --rm -p 8000:8000 licence-plates-identifier
```

If you want to avoid re-downloading the model weights every time you recreate the container, mount a cache volume:

```bash
docker run --rm -p 8000:8000 -v hf_cache:/root/.cache/huggingface licence-plates-identifier
```

### Option 2: Run locally with Python

Create a virtual environment (Python 3.12 recommended), install the dependencies, and start Uvicorn from the root folder:

```bash
python -m venv .venv
# Windows (PowerShell): .\.venv\Scripts\Activate.ps1
# Linux / macOS:        source .venv/bin/activate

pip install -r pipeline/requirements/requirements.txt
uvicorn pipeline.main:app --host 0.0.0.0 --port 8000
```

> Note: On the very first startup, the server downloads the YOLO and OCR model weights automatically, so it needs an internet connection and may take a few extra seconds before it's ready.

## Using the app

Once the server is running:

- Open `http://localhost:8000` in your browser and drag and drop an image.
- Interactive API docs are available at `http://localhost:8000/docs`.
- Health check endpoint: `GET http://localhost:8000/health`.

You can also call the prediction endpoint directly:

```bash
curl -X POST "http://localhost:8000/predict" -F "file=@car.jpg"
```

It returns JSON with the annotated image in base64 (`image_base64`), the detected plates (`box`, `text`, `char_probs`, `min_confidence`), and `inference_time_ms`.

## Note on the local scripts (`dataset/` and `model/`)

If you want to try the standalone scripts in `dataset/` or `model/`, keep in mind two things:
- They currently have my local folder paths hardcoded, so update `local_dir` / `folder_path` to match your machine.
