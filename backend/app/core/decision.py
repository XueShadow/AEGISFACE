from dataclasses import dataclass
from collections import deque
import statistics


@dataclass
class Decision:
    result: str
    live_score: float | None
    quality: float
    reason: str


class TemporalDecision:
    """Sliding-window vote: LIVE/SPOOF need (window-1) agreeing frames plus a median past the threshold."""
    def __init__(self, window=5, min_quality=0.35):
        self.window = max(3, window)
        self.min_quality = min_quality
        self.scores = deque(maxlen=self.window)
        self.qualities = deque(maxlen=self.window)

    def reset(self):
        self.scores.clear()
        self.qualities.clear()

    def add(self, score: float, quality: float, live_threshold: float, spoof_threshold: float):
        self.scores.append(score)
        self.qualities.append(quality)
        ms, mq = statistics.median(self.scores), statistics.median(self.qualities)
        if len(self.scores) < self.window:
            return Decision("UNCERTAIN", round(ms, 4), round(mq, 3),
                            f"Collecting stable evidence: {len(self.scores)} of {self.window} frames.")
        spoof_limit = 1.0 - spoof_threshold
        live_support = sum(v >= live_threshold for v in self.scores)
        spoof_support = sum(v <= spoof_limit for v in self.scores)
        if mq < self.min_quality:
            return Decision("UNCERTAIN", round(ms, 4), round(mq, 3), "Median face quality is insufficient.")
        if ms >= live_threshold and live_support >= self.window - 1:
            return Decision("LIVE", round(ms, 4), round(mq, 3), "Consistent live evidence across recent frames.")
        if ms <= spoof_limit and spoof_support >= self.window - 1:
            return Decision("SPOOF", round(ms, 4), round(mq, 3), "Consistent presentation-attack evidence across recent frames.")
        return Decision("UNCERTAIN", round(ms, 4), round(mq, 3), "Recent frame evidence is conflicting or insufficient.")
