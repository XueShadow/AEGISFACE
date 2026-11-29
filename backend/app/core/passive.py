from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np

# Supplementary replay cues. They are heuristic and uncalibrated: they only nudge the model score
# down (see PASSIVE_WEIGHT) and are never used as a stand-alone live/spoof verdict.


@dataclass
class PassiveSignals:
    moire: float   # 0..1 periodic high-frequency peaks (screen pixel grid / moire)
    glare: float   # 0..1 specular saturation (glossy screen/print)
    risk: float    # noisy-OR of the cues


def _crop(image, box, expand=1.2):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    s = max(w, h) * expand
    x1, y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x2, y2 = int(min(image.shape[1], cx + s / 2)), int(min(image.shape[0], cy + s / 2))
    return image[y1:y2, x1:x2]


def moire_score(gray: np.ndarray) -> float:
    g = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
    g -= g.mean()
    g *= np.outer(np.hanning(128), np.hanning(128)).astype(np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
    yy, xx = np.mgrid[-64:64, -64:64]
    r = np.hypot(xx, yy) / 64.0
    band = mag[(r > 0.30) & (r < 0.90)]
    if band.size == 0:
        return 0.0
    ratio = float(band.max() / (np.median(band) + 1e-6))
    return float(np.clip((ratio - 3.0) / 4.0, 0.0, 1.0))


def glare_score(crop_bgr: np.ndarray) -> float:
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    spec = (hsv[..., 2] > 245) & (hsv[..., 1] < 30)
    return float(np.clip(spec.mean() / 0.05, 0.0, 1.0))


def analyze_passive(image: np.ndarray, box) -> PassiveSignals:
    crop = _crop(image, box)
    if crop.size == 0:
        return PassiveSignals(0.0, 0.0, 0.0)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    m, g = moire_score(gray), glare_score(crop)
    return PassiveSignals(round(m, 3), round(g, 3), round(1 - (1 - m) * (1 - g), 3))
