from dotenv import load_dotenv
load_dotenv()
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = BASE_DIR / "weights"


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


# --- models -----------------------------------------------------------------
# Legacy single-model settings (still honoured when PAD_MODELS is not set).
MODEL_PATH = Path(os.getenv("PAD_MODEL_PATH", WEIGHTS_DIR / "MiniFASNetV2.onnx"))
LIVE_CLASS_INDEX = int(os.getenv("LIVE_CLASS_INDEX", "1"))
# Ensemble: comma-separated "file:crop_scale:live_class_index" entries, relative to weights/.
# Reference MiniFASNetV2 uses scale 2.7, MiniFASNetV1SE uses scale 4.0.
PAD_MODELS = os.getenv("PAD_MODELS", "").strip()
DETECTOR_MODEL_PATH = Path(os.getenv("DETECTOR_MODEL_PATH", WEIGHTS_DIR / "face_detection_yunet_2023mar.onnx"))
DETECTOR_SCORE_THRESHOLD = float(os.getenv("DETECTOR_SCORE_THRESHOLD", "0.8"))

# --- decision policy --------------------------------------------------------
LIVE_THRESHOLD = float(os.getenv("LIVE_THRESHOLD", "0.90"))
SPOOF_THRESHOLD = float(os.getenv("SPOOF_THRESHOLD", "0.90"))
TEMPORAL_WINDOW = int(os.getenv("TEMPORAL_WINDOW", "5"))
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "80"))
PASSIVE_WEIGHT = float(os.getenv("PASSIVE_WEIGHT", "0.15"))      # max score reduction from passive risk cues
MODEL_DISAGREEMENT_LIMIT = float(os.getenv("MODEL_DISAGREEMENT_LIMIT", "0.5"))
# Platt calibration of the ensemble score: p' = sigmoid(A * logit(p) + B). Identity (1, 0) until you fit
# it on YOUR data with `python -m scripts.evaluate --fit-calibration`.
CALIBRATION_A = float(os.getenv("CALIBRATION_A", "1.0"))
CALIBRATION_B = float(os.getenv("CALIBRATION_B", "0.0"))
# Run the bundled real/fake reference check at startup and refuse to use a model that fails it.
PAD_SELFTEST = _bool("PAD_SELFTEST", True)
MIN_QUALITY = float(os.getenv("MIN_QUALITY", "0.35"))

# --- active challenge -------------------------------------------------------
REQUIRE_CHALLENGE = _bool("REQUIRE_CHALLENGE", False)
CHALLENGE_STEPS = int(os.getenv("CHALLENGE_STEPS", "2"))
CHALLENGE_TIMEOUT_S = float(os.getenv("CHALLENGE_TIMEOUT_S", "20"))
SESSION_TTL_S = float(os.getenv("SESSION_TTL_S", "120"))
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "1000"))
MAX_SESSIONS_PER_IP = int(os.getenv("MAX_SESSIONS_PER_IP", "10"))   # stops one client evicting everyone else's sessions
SESSION_MAX_AGE_S = float(os.getenv("SESSION_MAX_AGE_S", "600"))    # absolute lifetime; activity cannot extend it

# --- service ----------------------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./aegisface.db")
CORS_ORIGINS = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(5 * 1024 * 1024)))
API_KEY = os.getenv("API_KEY", "").strip()                      # empty = auth disabled (dev only)
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "240"))
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "30"))         # 0 = keep forever

# Comma-separated IPs/CIDRs of reverse proxies whose X-Forwarded-For / X-Forwarded-Proto are trusted.
# Empty (default) = ignore those headers entirely, so clients cannot spoof their address.
TRUSTED_PROXIES = [p.strip() for p in os.getenv("TRUSTED_PROXIES", "").split(",") if p.strip()]
REQUIRE_HTTPS = _bool("REQUIRE_HTTPS", False)                   # reject plain-HTTP requests (except /api/health)
