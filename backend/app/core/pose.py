from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Pose:
    yaw: float      # (nose_x - eye_mid_x) / inter-ocular distance. Negative = subject turned to THEIR right.
    pitch: float    # nose position between eye line (0) and mouth line (1)
    roll: float     # degrees


def estimate_pose(lm: np.ndarray) -> Pose | None:
    if lm is None or lm.shape != (5, 2):
        return None
    r_eye, l_eye, nose, r_mouth, l_mouth = lm
    iod = float(np.linalg.norm(l_eye - r_eye))
    if iod < 1e-3:
        return None
    eye_mid = (r_eye + l_eye) / 2
    mouth_mid = (r_mouth + l_mouth) / 2
    span = float(mouth_mid[1] - eye_mid[1])
    if span < 1e-3:
        return None
    yaw = float((nose[0] - eye_mid[0]) / iod)
    pitch = float((nose[1] - eye_mid[1]) / span)
    roll = float(np.degrees(np.arctan2(l_eye[1] - r_eye[1], l_eye[0] - r_eye[0])))
    return Pose(yaw, pitch, roll)
