from dotenv import load_dotenv
load_dotenv()
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = BASE_DIR / "weights"
MODEL_PATH = Path(os.getenv("PAD_MODEL_PATH", WEIGHTS_DIR / "MiniFASNetV2.onnx"))
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./aegisface.db")
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
]
LIVE_CLASS_INDEX = int(os.getenv("LIVE_CLASS_INDEX", "1"))
LIVE_THRESHOLD = float(os.getenv("LIVE_THRESHOLD", "0.90"))
SPOOF_THRESHOLD = float(os.getenv("SPOOF_THRESHOLD", "0.90"))
TEMPORAL_WINDOW = int(os.getenv("TEMPORAL_WINDOW", "5"))
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "80"))
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))
