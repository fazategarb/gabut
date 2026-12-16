from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .config import CLASS_NAMES, CORS_ORIGINS, IMG_SIZE, get_model_path
from .detector import ONNXYOLODetector

detector: ONNXYOLODetector | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global detector
    detector = ONNXYOLODetector(model_path=get_model_path())
    yield
    detector = None


app = FastAPI(
    title="GABUT Gesture Detection API",
    description="Backend inferensi YOLOv8 ONNX untuk deteksi gesture tangan operasional dan darurat.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS if CORS_ORIGINS else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_detector() -> ONNXYOLODetector:
    global detector
    if detector is None:
        detector = ONNXYOLODetector(model_path=get_model_path())
    return detector


def _decode_image_bytes(raw: bytes) -> np.ndarray | None:
    if not raw:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@app.get("/health")
def health() -> dict:
    det = _get_detector()
    return {
        "status": "ok",
        "model_loaded": det.is_loaded,
        "model_path": str(det.model_path),
        "classes": list(CLASS_NAMES),
        "input_size": IMG_SIZE,
        "detail": det.load_error,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    det = _get_detector()
    if not det.is_loaded:
        raise HTTPException(status_code=503, detail=det.load_error or "Model ONNX belum tersedia.")

    raw = await file.read()
    image = _decode_image_bytes(raw)
    if image is None:
        raise HTTPException(status_code=400, detail="File gambar tidak valid atau gagal didekode.")

    return det.predict(image)


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket) -> None:
    await websocket.accept()
    det = _get_detector()
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            raw_bytes: bytes | None = message.get("bytes")
            if raw_bytes is None and message.get("text"):
                text_payload = message["text"]
                if text_payload.startswith("{"):
                    parsed = json.loads(text_payload)
                    b64_str = parsed.get("image", "")
                else:
                    b64_str = text_payload
                if "," in b64_str:
                    b64_str = b64_str.split(",", 1)[1]
                raw_bytes = base64.b64decode(b64_str)

            if not det.is_loaded:
                await websocket.send_json(
                    {
                        "error": det.load_error or "Model ONNX belum tersedia.",
                        "code": 503,
                        "detections": [],
                        "has_emergency": False,
                    }
                )
                continue

            image = _decode_image_bytes(raw_bytes or b"")
            if image is None:
                await websocket.send_json(
                    {
                        "error": "Frame gambar tidak valid.",
                        "code": 400,
                        "detections": [],
                        "has_emergency": False,
                    }
                )
                continue

            await websocket.send_json(det.predict(image))
    except WebSocketDisconnect:
        return
