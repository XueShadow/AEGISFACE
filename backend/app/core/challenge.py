from __future__ import annotations
import secrets
import time
from dataclasses import dataclass, field
from .pose import Pose

YAW_TARGET = 0.22       # |yaw| needed to count as a head turn (inter-ocular units)
PITCH_TARGET = 0.14     # pitch delta from baseline
NEUTRAL_YAW = 0.12
NEUTRAL_PITCH = 0.07
HOLD_FRAMES = 2

CHALLENGES = {
    "TURN_RIGHT": "Turn your head slowly to YOUR RIGHT",
    "TURN_LEFT": "Turn your head slowly to YOUR LEFT",
    "LOOK_UP": "Tilt your head UP",
    "LOOK_DOWN": "Tilt your head DOWN",
}


def _reached(name: str, pose: Pose, base_pitch: float) -> bool:
    if name == "TURN_RIGHT": return pose.yaw <= -YAW_TARGET
    if name == "TURN_LEFT": return pose.yaw >= YAW_TARGET
    if name == "LOOK_UP": return pose.pitch - base_pitch <= -PITCH_TARGET
    if name == "LOOK_DOWN": return pose.pitch - base_pitch >= PITCH_TARGET
    return False


def _neutral(pose: Pose, base_pitch: float) -> bool:
    return abs(pose.yaw) < NEUTRAL_YAW and abs(pose.pitch - base_pitch) < NEUTRAL_PITCH


@dataclass
class ChallengeEngine:
    """
    Randomised head-pose challenge. Each step needs: neutral pose first, then the target pose held
    for HOLD_FRAMES consecutive frames, before the deadline. Sequence comes from `secrets` (unpredictable).
    Head-pose prompts can still be replayed/synthesised: this raises the bar, it is not proof of liveness.
    """
    steps: list[str]
    timeout_s: float
    started: float = field(default_factory=time.monotonic)
    index: int = 0
    status: str = "in_progress"          # in_progress | passed | expired
    seen_neutral: bool = False
    hold: int = 0
    base_pitch: float = 0.5
    _base: list[float] = field(default_factory=list)

    @classmethod
    def new(cls, n_steps: int, timeout_s: float):
        pool = list(CHALLENGES)
        steps: list[str] = []
        while len(steps) < max(1, n_steps):
            pick = secrets.choice(pool)
            if not steps or pick != steps[-1]:     # no immediate repeat
                steps.append(pick)
        return cls(steps, timeout_s)

    @property
    def current(self) -> str | None:
        return self.steps[self.index] if self.status == "in_progress" else None

    def remaining(self) -> float:
        return max(0.0, self.timeout_s - (time.monotonic() - self.started))

    def update(self, pose: Pose | None):
        if self.status != "in_progress":
            return
        if self.remaining() <= 0:
            self.status = "expired"
            return
        if pose is None:
            return
        if len(self._base) < 3 and abs(pose.yaw) < NEUTRAL_YAW:     # calibrate neutral pitch
            self._base.append(pose.pitch)
            self.base_pitch = sorted(self._base)[len(self._base) // 2]
            return
        name = self.steps[self.index]
        if not self.seen_neutral:
            self.seen_neutral = _neutral(pose, self.base_pitch)
            return
        if _reached(name, pose, self.base_pitch):
            self.hold += 1
            if self.hold >= HOLD_FRAMES:
                self.index += 1
                self.seen_neutral, self.hold = False, 0
                if self.index >= len(self.steps):
                    self.status = "passed"
        else:
            self.hold = 0

    def public(self) -> dict:
        cur = self.current
        return {
            "required": True, "status": self.status, "steps": self.steps, "index": self.index,
            "total": len(self.steps), "current": cur,
            "instruction": CHALLENGES.get(cur) if cur else None,
            "remaining_s": round(self.remaining(), 1) if self.status == "in_progress" else 0.0,
            "neutral_ok": self.seen_neutral,
        }
