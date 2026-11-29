"""PAD evaluation metrics (ISO/IEC 30107-3 style). Score = P(live). Higher means more live."""
from __future__ import annotations
import numpy as np


def apcer_bpcer(live_scores, spoof_scores, threshold: float):
    live, spoof = np.asarray(live_scores, float), np.asarray(spoof_scores, float)
    apcer = float((spoof >= threshold).mean()) if spoof.size else float("nan")   # attacks accepted as live
    bpcer = float((live < threshold).mean()) if live.size else float("nan")      # bona fide rejected
    return apcer, bpcer


def acer(live_scores, spoof_scores, threshold: float) -> float:
    a, b = apcer_bpcer(live_scores, spoof_scores, threshold)
    return (a + b) / 2


def eer(live_scores, spoof_scores):
    """Returns (eer, threshold) at the point where APCER ~= BPCER."""
    cand = np.unique(np.concatenate([np.asarray(live_scores, float), np.asarray(spoof_scores, float), [0.0, 1.0]]))
    best = (2.0, 0.5, 0.0)
    for t in cand:
        a, b = apcer_bpcer(live_scores, spoof_scores, float(t))
        gap = abs(a - b)
        if gap < best[0]:
            best = (gap, float(t), (a + b) / 2)
    return best[2], best[1]


def threshold_for_apcer(live_scores, spoof_scores, max_apcer: float = 0.01):
    """Lowest threshold whose APCER <= max_apcer (minimises BPCER under a security constraint)."""
    for t in np.unique(np.concatenate([np.asarray(live_scores, float), np.asarray(spoof_scores, float), [1.0]])):
        a, b = apcer_bpcer(live_scores, spoof_scores, float(t))
        if a <= max_apcer:
            return float(t), a, b
    return 1.0, 0.0, 1.0
