from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests
from websockets.sync.client import connect as ws_connect

OPERATIONAL_COLOR_BGR = (129, 185, 16)
EMERGENCY_COLOR_BGR = (68, 68, 239)


def draw_overlay(
    frame: np.ndarray,
    result: dict[str, Any],
    fps: float | None = None,
) -> np.ndarray:
    """Draw bounding boxes, class labels, FPS, and emergency banner on a frame."""
    canvas = frame.copy()
    detections = result.get("detections", [])
    has_emergency = bool(result.get("has_emergency", False))
    error_msg = result.get("error")

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        label = det["label"]
        conf = float(det["confidence"])
        is_emerg = bool(det.get("is_emergency", False))
        color = EMERGENCY_COLOR_BGR if is_emerg else OPERATIONAL_COLOR_BGR

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        text = f"{label} {conf * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = y1 - 8 if y1 - th - 10 >= 0 else y1 + th + 6
        cv2.rectangle(canvas, (x1, ty - th - 4), (x1 + tw + 10, ty + 4), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + 5, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    if has_emergency:
        h, w = canvas.shape[:2]
        cv2.rectangle(canvas, (0, 0), (w, 46), (0, 0, 200), -1)
        cv2.putText(
            canvas,
            "PERINGATAN DARURAT: HELP ME TERDETEKSI",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    status_parts = []
    if fps is not None:
        status_parts.append(f"FPS: {fps:.1f}")
    if "inference_ms" in result:
        status_parts.append(f"API: {result['inference_ms']:.1f} ms")
    if status_parts:
        y_pos = 72 if has_emergency else 28
        cv2.putText(
            canvas,
            " | ".join(status_parts),
            (14, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )

    if error_msg:
        h, w = canvas.shape[:2]
        cv2.rectangle(canvas, (0, h - 34), (w, h), (30, 64, 175), -1)
        cv2.putText(
            canvas,
            str(error_msg)[:90],
            (12, h - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas


def predict_http(
    session: requests.Session, http_url: str, jpeg_bytes: bytes
) -> dict[str, Any]:
    try:
        res = session.post(
            http_url,
            files={"file": ("frame.jpg", jpeg_bytes, "image/jpeg")},
            timeout=5.0,
        )
        data = res.json()
        if not res.ok:
            return {"detections": [], "has_emergency": False, "error": data.get("detail", f"HTTP {res.status_code}")}
        return data
    except Exception as exc:
        return {"detections": [], "has_emergency": False, "error": f"HTTP error: {exc}"}


def run_image_mode(
    image_path: Path, http_url: str, no_display: bool = False
) -> int:
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Gagal membaca gambar: {image_path}")
        return 1

    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        print("Gagal mengenkode gambar ke JPEG.")
        return 1

    with requests.Session() as session:
        result = predict_http(session, http_url, buf.tobytes())

    print("Hasil deteksi:", result)
    if no_display:
        return 0

    annotated = draw_overlay(frame, result)
    cv2.imshow("GABUT Desktop Client (Image)", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    return 0


def run_webcam_mode(ws_url: str, http_url: str, camera_idx: int) -> int:
    cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        print(f"Tidak dapat membuka kamera index {camera_idx}.")
        return 1

    http_session = requests.Session()
    ws_conn = None
    prev_t = time.perf_counter()

    try:
        try:
            ws_conn = ws_connect(ws_url, open_timeout=3)
            print(f"Terhubung ke WebSocket: {ws_url}")
        except Exception:
            ws_conn = None
            print(f"WebSocket tidak tersedia, menggunakan fallback HTTP: {http_url}")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if not ok:
                continue
            jpeg_bytes = buf.tobytes()

            if ws_conn is not None:
                try:
                    ws_conn.send(jpeg_bytes)
                    import json
                    result = json.loads(ws_conn.recv())
                except Exception:
                    ws_conn = None
                    result = predict_http(http_session, http_url, jpeg_bytes)
            else:
                result = predict_http(http_session, http_url, jpeg_bytes)

            now = time.perf_counter()
            fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now

            annotated = draw_overlay(frame, result, fps=fps)
            cv2.imshow("GABUT Desktop Client (Tekan Q untuk keluar)", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        if ws_conn is not None:
            ws_conn.close()
        http_session.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GABUT Desktop Client — deteksi gesture real-time via OpenCV + API."
    )
    parser.add_argument(
        "--ws-url",
        default="ws://localhost:8000/ws/predict",
        help="Alamat WebSocket endpoint backend API.",
    )
    parser.add_argument(
        "--http-url",
        default="http://localhost:8000/predict",
        help="Alamat HTTP fallback endpoint backend API.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Indeks kamera OpenCV (default: 0).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Opsional: path gambar statis untuk pengujian tanpa webcam.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Jangan buka jendela GUI OpenCV (khusus mode --image).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.image is not None:
        return run_image_mode(args.image, args.http_url, no_display=args.no_display)
    return run_webcam_mode(args.ws_url, args.http_url, args.camera)


if __name__ == "__main__":
    raise SystemExit(main())
