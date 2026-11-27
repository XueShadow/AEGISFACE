from dataclasses import dataclass
from .liveness import AntiSpoofModel

@dataclass
class Decision:
    result: str
    live_score: float | None
    quality: float
    reason: str

def evaluate(image, box, detector, pad_model, live_threshold=0.80, spoof_threshold=0.80):
    x, y, w, h = box
    frame_h, frame_w = image.shape[:2]
    # Quality proxy only: face size and exposure. It is not a calibrated quality model.
    face = image[y:y+h, x:x+w]
    if face.size == 0:
        return Decision("UNCERTAIN", None, 0.0, "Invalid face crop.")
    import cv2
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean()) / 255.0
    size_score = min(1.0, min(w, h) / 160.0)
    exposure_score = max(0.0, 1.0 - abs(brightness - 0.5) / 0.5)
    quality = round(0.65 * size_score + 0.35 * exposure_score, 3)

    if not pad_model.ready:
        return Decision("UNCERTAIN", None, quality, "Anti-spoof model is not installed or failed to load.")
    if min(w, h) < 80 or quality < 0.35:
        return Decision("UNCERTAIN", None, quality, "Face image quality is insufficient.")
    score = pad_model.predict(image, box)
    if score is None:
        return Decision("UNCERTAIN", None, quality, "Model output could not be interpreted.")
    if score >= live_threshold:
        return Decision("LIVE", round(score, 4), quality, "PAD model classified this frame as live.")
    if score <= (1.0 - spoof_threshold):
        return Decision("SPOOF", round(score, 4), quality, "PAD model indicates a possible presentation attack.")
    return Decision("UNCERTAIN", round(score, 4), quality, "Model confidence is within the uncertainty band.")
