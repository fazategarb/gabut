from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

API_DIR = Path(__file__).resolve().parents[1]
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app import main as api_main  # noqa: E402
from app.detector import ONNXYOLODetector, letterbox_image  # noqa: E402


class _FakeInput:
    name = "images"


class _FakeSession:
    """Minimal ONNX Runtime session stub for isolated API integration tests."""

    def __init__(self, output: np.ndarray) -> None:
        self._output = output

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput()]

    def run(self, _output_names, _inputs) -> list[np.ndarray]:
        return [self._output]


def _encode_dummy_jpg(width: int = 640, height: int = 480) -> bytes:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_letterbox_preserves_aspect_ratio() -> None:
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    padded, scale, pad_left, pad_top = letterbox_image(img, 416)
    assert padded.shape == (416, 416, 3)
    assert abs(scale - (416 / 640)) < 1e-6
    assert pad_left == 0
    assert pad_top == 52  # (416 - 312) / 2


def test_postprocess_unscales_and_applies_nms() -> None:
    det = ONNXYOLODetector(model_path=Path("non_existent_model.onnx"))
    # Output shape (1, 12, 3): two overlapping "Help Me" (cls 0) + one "Level 1" (cls 1)
    raw = np.zeros((1, 12, 3), dtype=np.float32)
    # Anchor 0: Help Me at center (208, 208), size (104, 104) in 416x416 space
    raw[0, :4, 0] = [208.0, 208.0, 104.0, 104.0]
    raw[0, 4 + 0, 0] = 0.91
    # Anchor 1: overlapping Help Me (should be suppressed by NMS)
    raw[0, :4, 1] = [210.0, 210.0, 102.0, 102.0]
    raw[0, 4 + 0, 1] = 0.72
    # Anchor 2: Level 1 at (104, 156), size (52, 52)
    raw[0, :4, 2] = [104.0, 156.0, 52.0, 52.0]
    raw[0, 4 + 1, 2] = 0.80

    detections = det.postprocess(raw, orig_shape=(480, 640), scale=416 / 640, pad_left=0, pad_top=52)
    assert len(detections) == 2
    assert detections[0].label == "Help Me"
    assert detections[0].is_emergency is True
    assert detections[0].bbox == [240, 160, 400, 320]
    assert detections[1].label == "Level 1"
    assert detections[1].is_emergency is False


def test_api_returns_503_when_model_missing() -> None:
    api_main.detector = ONNXYOLODetector(model_path=Path("missing_model.onnx"))
    client = TestClient(api_main.app)

    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["model_loaded"] is False

    pred_res = client.post(
        "/predict",
        files={"file": ("sample.jpg", _encode_dummy_jpg(), "image/jpeg")},
    )
    assert pred_res.status_code == 503


def test_predict_rest_and_websocket_with_stub_session() -> None:
    raw = np.zeros((1, 12, 1), dtype=np.float32)
    raw[0, :4, 0] = [208.0, 208.0, 104.0, 104.0]
    raw[0, 4 + 0, 0] = 0.88

    det = ONNXYOLODetector(model_path=Path("missing_model.onnx"))
    det.session = _FakeSession(raw)
    det.input_name = "images"
    det.load_error = None
    api_main.detector = det

    client = TestClient(api_main.app)
    jpg_bytes = _encode_dummy_jpg()

    res = client.post("/predict", files={"file": ("frame.jpg", jpg_bytes, "image/jpeg")})
    assert res.status_code == 200
    body = res.json()
    assert body["has_emergency"] is True
    assert len(body["detections"]) == 1
    assert body["detections"][0]["label"] == "Help Me"

    bad_res = client.post("/predict", files={"file": ("bad.jpg", b"not-an-image", "image/jpeg")})
    assert bad_res.status_code == 400

    with client.websocket_connect("/ws/predict") as ws:
        ws.send_bytes(jpg_bytes)
        ws_body = ws.receive_json()
        assert ws_body["has_emergency"] is True
        assert ws_body["detections"][0]["label"] == "Help Me"
