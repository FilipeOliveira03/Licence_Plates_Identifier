import base64
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
from fast_plate_ocr import LicensePlateRecognizer
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from huggingface_hub import hf_hub_download
from pydantic import BaseModel
from ultralytics import YOLO

# --- Configurações e limites ---
BASE_DIR = Path(__file__).resolve().parent
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 1920              # Redimensiona se largura ou altura > 1920px
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}

# Estado global para os modelos (carregados uma única vez no arranque)
models = {}


# --- Modelos Pydantic (Contrato da API) ---
class PlateDetection(BaseModel):
    box: List[int]
    text: str
    char_probs: List[float]
    min_confidence: float


class PredictResponse(BaseModel):
    image_base64: str
    plates: List[PlateDetection]
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str


# --- Ciclo de vida da aplicação (carregamento único) ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    weights_path = hf_hub_download(
        "yasirfaizahmed/license-plate-object-detection", "best.pt"
    )
    models["device"] = device
    models["yolo"] = YOLO(weights_path)
    models["ocr"] = LicensePlateRecognizer("cct-s-v2-global-model")
    print("Models loaded successfully.")

    yield

    models.clear()


app = FastAPI(title="License Plate Identifier API", lifespan=lifespan)

# Permite chamadas do frontend local ou em outro domínio
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Funções auxiliares de imagem ---
def resize_if_needed(image: np.ndarray, max_dim: int = MAX_IMAGE_DIMENSION) -> np.ndarray:
    """Redimensiona mantendo o rácio se a imagem exceder max_dim."""
    h, w = image.shape[:2]
    largest_side = max(h, w)
    if largest_side <= max_dim:
        return image

    scale = max_dim / largest_side
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def draw_box(image: np.ndarray, x1: int, y1: int, x2: int, y2: int, thickness: int) -> None:
    """Caixa vermelha com contorno branco por baixo (visível mesmo em carros vermelhos)."""
    cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), thickness + 2)
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), thickness)  # BGR: vermelho


def draw_label(
    image: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    y2: int,
    font_scale: float,
    thickness: int,
) -> None:
    """Escreve o texto sobre um retângulo sólido, com cores que contrastam com a zona."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = 4
    h_img, w_img = image.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    label_w = tw + 2 * pad
    label_h = th + baseline + 2 * pad

    top = y1 - label_h - 2
    if top < 0:
        top = y2 + 2
    bottom = top + label_h

    left = max(0, min(x1, w_img - label_w))
    right = left + label_w

    region = image[max(top, 0) : min(bottom, h_img), left:right]
    if region.size > 0:
        b, g, r = region.reshape(-1, 3).mean(axis=0)
        luminance = 0.114 * b + 0.587 * g + 0.299 * r
    else:
        luminance = 0

    if luminance > 127:
        bg_color, text_color = (0, 0, 0), (255, 255, 255)
    else:
        bg_color, text_color = (255, 255, 255), (0, 0, 0)

    cv2.rectangle(image, (left, top), (right, bottom), bg_color, -1)
    cv2.putText(
        image,
        text,
        (left + pad, bottom - pad - baseline),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def detect_and_read_plates(img: np.ndarray):
    """Executa YOLO + OCR e devolve a imagem desenhada e a lista de deteções."""
    output = img.copy()
    yolo_result = models["yolo"].predict(
        source=img, device=models["device"], verbose=False
    )
    boxes = yolo_result[0].boxes

    if boxes is None or len(boxes) == 0:
        return output, []

    h_img, w_img = img.shape[:2]
    font_scale = max(w_img / 1000, 0.5)
    text_thickness = max(1, round(font_scale * 2))
    box_thickness = max(1, round(w_img / 400))

    plates_recognized: List[PlateDetection] = []

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        cropped_image = img[y1:y2, x1:x2]
        if cropped_image.size == 0:
            continue

        scale = 120 / cropped_image.shape[0]
        cropped_image = cv2.resize(
            cropped_image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

        ocr_result = models["ocr"].run(cropped_image, return_confidence=True)
        prediction = ocr_result[0]

        text = str(prediction.plate).strip()
        display_text = text if text else "Can't detect"

        char_probs = [round(float(p), 4) for p in prediction.char_probs]
        min_confidence = min(char_probs) if char_probs else 0.0

        draw_box(output, x1, y1, x2, y2, box_thickness)
        draw_label(output, display_text, x1, y1, y2, font_scale, text_thickness)

        plates_recognized.append(
            PlateDetection(
                box=[x1, y1, x2, y2],
                text=text,
                char_probs=char_probs,
                min_confidence=min_confidence,
            )
        )

    return output, plates_recognized


# --- Endpoints ---
@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    # 1. Validação do tipo de ficheiro
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Tipo de ficheiro não suportado: '{file.content_type}'. Use JPEG, PNG ou WebP.",
        )

    # 2. Leitura e validação de tamanho
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="O ficheiro enviado está vazio.")

    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Ficheiro demasiado grande. O limite máximo é {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB.",
        )

    # 3. Descodificação com OpenCV
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(
            status_code=400,
            detail="Não foi possível descodificar a imagem. Confirme que o ficheiro é uma imagem válida.",
        )

    # 4. Redimensionamento se for enorme
    img = resize_if_needed(img, MAX_IMAGE_DIMENSION)

    # 5. Inferência e medição do tempo
    start_time = time.perf_counter()
    output_img, plates = detect_and_read_plates(img)
    inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # 6. Codificação da imagem anotada para base64
    success, encoded_img = cv2.imencode(".jpg", output_img)
    if not success:
        raise HTTPException(
            status_code=500, detail="Erro interno ao codificar a imagem de saída."
        )

    image_base64 = base64.b64encode(encoded_img.tobytes()).decode("utf-8")

    return PredictResponse(
        image_base64=image_base64,
        plates=plates,
        inference_time_ms=inference_time_ms,
    )