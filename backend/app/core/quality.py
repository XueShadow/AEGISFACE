from __future__ import annotations
from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class Quality:
    score: float
    issues: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def assess_quality(image: np.ndarray, box, min_face: int = 80, check_frontal=None) -> Quality:
    """Heuristic capture-quality proxy: size, sharpness, exposure, contrast, framing. Not a calibrated model."""
    x, y, w, h = box
    ih, iw = image.shape[:2]
    face = image[y:y + h, x:x + w]
    if face.size == 0:
        return Quality(0.0, ["invalid face crop"])
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean()) / 255.0
    contrast = float(gray.std()) / 255.0
    size = min(w, h)

    size_s = min(1.0, size / 160.0)
    sharp_s = min(1.0, sharp / 120.0)
    expo_s = max(0.0, 1.0 - abs(brightness - 0.5) / 0.5)
    contrast_s = min(1.0, contrast / 0.18)
    score = 0.35 * size_s + 0.25 * sharp_s + 0.25 * expo_s + 0.15 * contrast_s

    issues = []
    if size < min_face: issues.append("face too small - move closer")
    if sharp < 25: issues.append("image blurry - hold still")
    if brightness < 0.22: issues.append("too dark")
    if brightness > 0.82: issues.append("overexposed")
    if contrast < 0.05: issues.append("low contrast")
    margin = 2
    if x <= margin or y <= margin or x + w >= iw - margin or y + h >= ih - margin:
        issues.append("face touches frame edge")
    if check_frontal is False:
        issues.append("face not frontal")
    return Quality(round(score, 3), issues, {
        "size": size, "sharpness": round(sharp, 1), "brightness": round(brightness, 3), "contrast": round(contrast, 3)})
