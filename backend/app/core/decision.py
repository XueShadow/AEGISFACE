from dataclasses import dataclass
from collections import deque
import statistics
from .liveness import AntiSpoofModel

@dataclass
class Decision:
    result: str
    live_score: float | None
    quality: float
    reason: str

class TemporalDecision:
    def __init__(self, window=5):
        self.window = max(3, window)
        self.scores = deque(maxlen=self.window)
        self.qualities = deque(maxlen=self.window)

    def reset(self):
        self.scores.clear()
        self.qualities.clear()

    def add(self, score: float, quality: float, live_threshold: float, spoof_threshold: float):
        self.scores.append(score)
        self.qualities.append(quality)
        if len(self.scores) < self.window:
            return Decision(
                "UNCERTAIN",
                round(statistics.median(self.scores), 4),
                round(statistics.median(self.qualities), 3),
                f"Collecting stable evidence: {len(self.scores)} of {self.window} frames.",
            )

        median_score = statistics.median(self.scores)
        median_quality = statistics.median(self.qualities)
        live_support = sum(value >= live_threshold for value in self.scores)
        spoof_limit = 1.0 - spoof_threshold
        spoof_support = sum(value <= spoof_limit for value in self.scores)

        if median_quality < 0.35:
            return Decision("UNCERTAIN", round(median_score, 4), round(median_quality, 3),
                            "Median face quality is insufficient.")
        if median_score >= live_threshold and live_support >= self.window - 1:
            return Decision("LIVE", round(median_score, 4), round(median_quality, 3),
                            "Consistent live evidence across recent frames.")
        if median_score <= spoof_limit and spoof_support >= self.window - 1:
            return Decision("SPOOF", round(median_score, 4), round(median_quality, 3),
                            "Consistent presentation-attack evidence across recent frames.")
        return Decision("UNCERTAIN", round(median_score, 4), round(median_quality, 3),
                        "Recent frame evidence is conflicting or insufficient.")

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
