from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class Face:
    box: tuple[int, int, int, int]            # x, y, w, h
    landmarks: np.ndarray | None = None       # (5, 2): subject-right eye, subject-left eye, nose, right mouth, left mouth
    score: float = 1.0


class FaceDetector:
    """
    YuNet (OpenCV FaceDetectorYN) with 5-point landmarks when the ONNX file is present.
    Falls back to the Haar cascade (no landmarks, so no head-pose challenges) otherwise.
    """
    def __init__(self, model_path: Path | None = None, score_threshold: float = 0.8):
        self.backend = "haar"
        self.load_error: str | None = None
        self.yunet = None
        self.score_threshold = score_threshold
        if model_path is not None and Path(model_path).exists():
            try:
                self.yunet = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), score_threshold, 0.3, 5000)
                self.backend = "yunet"
            except Exception as exc:  # pragma: no cover - depends on OpenCV build
                self.load_error = f"YuNet failed to load: {exc}"
        elif model_path is not None:
            self.load_error = f"YuNet model not found ({model_path}); using Haar fallback."
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.yunet is None and self.cascade.empty():
            raise RuntimeError("No face detector could be loaded.")

    @property
    def has_landmarks(self) -> bool:
        return self.yunet is not None

    def detect(self, image: np.ndarray) -> list[Face]:
        return self._detect_yunet(image) if self.yunet is not None else self._detect_haar(image)

    def _detect_yunet(self, image):
        h, w = image.shape[:2]
        self.yunet.setInputSize((w, h))
        _, rows = self.yunet.detect(image)
        faces = []
        if rows is None:
            return faces
        for r in rows:
            x, y, fw, fh = (int(round(v)) for v in r[:4])
            x, y = max(0, x), max(0, y)
            fw, fh = min(fw, w - x), min(fh, h - y)
            if fw < 20 or fh < 20:
                continue
            lm = np.array(r[4:14], dtype=np.float32).reshape(5, 2)
            faces.append(Face((x, y, fw, fh), lm, float(r[14])))
        return faces

    def _detect_haar(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        return [Face((int(x), int(y), int(w), int(h))) for x, y, w, h in boxes]


def expanded_face_crop(image, box, scale=2.7, size=80):
    """Silent-Face style crop: scale the box around its centre, shift (not clip) it back into the frame."""
    h, w = image.shape[:2]
    x, y, bw, bh = box
    if bw <= 0 or bh <= 0:
        return None
    scale = min((h - 1) / bh, (w - 1) / bw, scale)
    nw, nh = bw * scale, bh * scale
    cx, cy = x + bw / 2, y + bh / 2
    x1, y1 = cx - nw / 2, cy - nh / 2
    x2, y2 = cx + nw / 2, cy + nh / 2
    if x1 < 0: x2 -= x1; x1 = 0
    if y1 < 0: y2 -= y1; y1 = 0
    if x2 > w - 1: x1 -= x2 - (w - 1); x2 = w - 1
    if y2 > h - 1: y1 -= y2 - (h - 1); y2 = h - 1
    crop = image[int(max(0, y1)):int(y2) + 1, int(max(0, x1)):int(x2) + 1]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
