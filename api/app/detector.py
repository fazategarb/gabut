from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

from .config import CLASS_NAMES, CONF_THRESHOLD, EMERGENCY_CLASS, IMG_SIZE, IOU_THRESHOLD


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox: list[int]
    is_emergency: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def letterbox_image(
    image: np.ndarray, target_size: int = IMG_SIZE
) -> tuple[np.ndarray, float, int, int]:
    """Resize image proportionally with constant padding to match YOLO input size."""
    orig_h, orig_w = image.shape[:2]
    scale = min(target_size / orig_h, target_size / orig_w)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = (target_size - new_w) / 2.0
    dh = (target_size - new_h) / 2.0
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    # Guarantee exact target_size in case of rounding
    if padded.shape[0] != target_size or padded.shape[1] != target_size:
        padded = cv2.resize(padded, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
    return padded, scale, left, top


class ONNXYOLODetector:
    """ONNX Runtime wrapper for YOLOv8 object detection models."""

    def __init__(
        self,
        model_path: Path,
        class_names: tuple[str, ...] = CLASS_NAMES,
        img_size: int = IMG_SIZE,
        conf_threshold: float = CONF_THRESHOLD,
        iou_threshold: float = IOU_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names = class_names
        self.img_size = img_size
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.session: ort.InferenceSession | None = None
        self.input_name: str | None = None
        self.load_error: str | None = None
        self.load()

    @property
    def is_loaded(self) -> bool:
        return self.session is not None and self.input_name is not None

    def load(self) -> None:
        if not self.model_path.exists():
            self.session = None
            self.input_name = None
            self.load_error = (
                f"Model ONNX tidak ditemukan di '{self.model_path}'. "
                "Jalankan notebook 02 & 03 di Google Colab lalu salin yolov8n_best.onnx ke folder models/."
            )
            return

        try:
            providers = ["CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            self.session = ort.InferenceSession(str(self.model_path), providers=providers)
            self.input_name = self.session.get_inputs()[0].name
            self.load_error = None
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            self.session = None
            self.input_name = None
            self.load_error = f"Gagal memuat model ONNX: {exc}"

    def preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        padded, scale, pad_left, pad_top = letterbox_image(image_bgr, self.img_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = rgb.transpose(2, 0, 1)
        tensor = np.ascontiguousarray(chw, dtype=np.float32) / 255.0
        return np.expand_dims(tensor, axis=0), scale, pad_left, pad_top

    def postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: tuple[int, int],
        scale: float,
        pad_left: int,
        pad_top: int,
    ) -> list[Detection]:
        preds = np.squeeze(raw_output, axis=0) if raw_output.ndim == 3 else raw_output
        expected_cols = 4 + len(self.class_names)
        if preds.ndim != 2:
            return []
        if preds.shape[0] == expected_cols and preds.shape[1] != expected_cols:
            preds = preds.T

        if preds.shape[1] < expected_cols:
            return []

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:expected_cols]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_scores)), class_ids]

        mask = confidences >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_cxcywh = boxes_cxcywh[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        orig_h, orig_w = orig_shape
        cx = boxes_cxcywh[:, 0]
        cy = boxes_cxcywh[:, 1]
        bw = boxes_cxcywh[:, 2]
        bh = boxes_cxcywh[:, 3]

        x1 = np.clip((cx - bw / 2.0 - pad_left) / scale, 0.0, float(orig_w))
        y1 = np.clip((cy - bh / 2.0 - pad_top) / scale, 0.0, float(orig_h))
        x2 = np.clip((cx + bw / 2.0 - pad_left) / scale, 0.0, float(orig_w))
        y2 = np.clip((cy + bh / 2.0 - pad_top) / scale, 0.0, float(orig_h))

        # Class-aware NMS via coordinate offset per class
        max_wh = 4096.0
        nms_boxes = [
            [
                float(x1[i] + class_ids[i] * max_wh),
                float(y1[i] + class_ids[i] * max_wh),
                float(max(1.0, x2[i] - x1[i])),
                float(max(1.0, y2[i] - y1[i])),
            ]
            for i in range(len(class_ids))
        ]
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            confidences.tolist(),
            self.conf_threshold,
            self.iou_threshold,
        )
        if len(indices) == 0:
            return []

        flat_indices = np.array(indices).flatten().tolist()
        results: list[Detection] = []
        for idx in flat_indices:
            cls_id = int(class_ids[idx])
            label = self.class_names[cls_id]
            results.append(
                Detection(
                    class_id=cls_id,
                    label=label,
                    confidence=round(float(confidences[idx]), 4),
                    bbox=[int(round(x1[idx])), int(round(y1[idx])), int(round(x2[idx])), int(round(y2[idx]))],
                    is_emergency=(label == EMERGENCY_CLASS),
                )
            )
        results.sort(key=lambda d: d.confidence, reverse=True)
        return results

    def predict(self, image_bgr: np.ndarray) -> dict[str, Any]:
        if not self.is_loaded or self.session is None or self.input_name is None:
            raise RuntimeError(self.load_error or "Model ONNX belum dimuat.")

        orig_h, orig_w = image_bgr.shape[:2]
        t0 = time.perf_counter()
        tensor, scale, pad_left, pad_top = self.preprocess(image_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})
        detections = self.postprocess(
            outputs[0], (orig_h, orig_w), scale, pad_left, pad_top
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "detections": [d.to_dict() for d in detections],
            "has_emergency": any(d.is_emergency for d in detections),
            "inference_ms": inference_ms,
            "image_width": orig_w,
            "image_height": orig_h,
        }
