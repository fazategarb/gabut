import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "yolov8n_best.onnx"

CLASS_NAMES: tuple[str, ...] = (
    "Help Me",
    "Level 1",
    "Level 2",
    "Level 3",
    "Level 4",
    "Level 5",
    "Operating As Expected",
    "Turn-Down Operation",
)
EMERGENCY_CLASS = "Help Me"


def get_model_path() -> Path:
    env_path = os.environ.get("MODEL_PATH")
    return Path(env_path).expanduser() if env_path else DEFAULT_MODEL_PATH


IMG_SIZE = int(os.environ.get("IMG_SIZE", "416"))
CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", "0.35"))
IOU_THRESHOLD = float(os.environ.get("IOU_THRESHOLD", "0.45"))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
