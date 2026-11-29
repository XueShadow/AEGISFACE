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


# --- calibration -------------------------------------------------------------
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibrate(p: float, a: float = 1.0, b: float = 0.0) -> float:
    """Platt scaling of a P(live) score: sigmoid(a * logit(p) + b). (1, 0) is the identity."""
    if a == 1.0 and b == 0.0:
        return float(p)
    z = a * float(_logit(p)) + b
    return float(1.0 / (1.0 + np.exp(-z)))


def fit_platt(live_scores, spoof_scores, l2: float = 1e-3, iters: int = 100):
    """
    Fit (a, b) by class-balanced, L2-regularised logistic regression (Newton's method) so that the
    calibrated score is P(live | score) under a 50/50 prior. Returns (a, b).
    The regulariser pulls `a` toward 1 and `b` toward 0, which keeps the fit stable when the two
    classes are almost perfectly separable.
    """
    x = np.concatenate([_logit(live_scores), _logit(spoof_scores)])
    y = np.concatenate([np.ones(len(live_scores)), np.zeros(len(spoof_scores))])
    w = np.concatenate([np.full(len(live_scores), 0.5 / max(1, len(live_scores))),
                        np.full(len(spoof_scores), 0.5 / max(1, len(spoof_scores)))]) * len(x)
    theta = np.array([1.0, 0.0])
    prior = np.array([1.0, 0.0])
    X = np.stack([x, np.ones_like(x)], axis=1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ theta)))
        grad = X.T @ (w * (p - y)) / len(x) + l2 * (theta - prior)
        H = (X * (w * p * (1 - p))[:, None]).T @ X / len(x) + l2 * np.eye(2)
        step = np.linalg.solve(H, grad)
        theta = theta - step
        if np.abs(step).max() < 1e-9:
            break
    return float(theta[0]), float(theta[1])
