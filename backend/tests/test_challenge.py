import time
from app.core.challenge import ChallengeEngine
from app.core.pose import Pose, estimate_pose
import numpy as np


def neutral(): return Pose(0.0, 0.5, 0.0)


def feed(ch, poses):
    for p in poses:
        ch.update(p)


def test_sequence_is_random_without_immediate_repeat():
    for _ in range(50):
        ch = ChallengeEngine.new(4, 10)
        assert all(a != b for a, b in zip(ch.steps, ch.steps[1:]))


def test_passes_only_after_neutral_then_target_held():
    ch = ChallengeEngine(["TURN_LEFT", "TURN_RIGHT"], 10)
    feed(ch, [neutral()] * 3)                       # baseline calibration
    feed(ch, [neutral()])                           # neutral seen
    feed(ch, [Pose(0.4, 0.5, 0)])                   # one frame is not enough
    assert ch.index == 0
    feed(ch, [Pose(0.4, 0.5, 0)])
    assert ch.index == 1 and ch.status == "in_progress"
    feed(ch, [neutral(), Pose(-0.4, 0.5, 0), Pose(-0.4, 0.5, 0)])
    assert ch.status == "passed"


def test_wrong_direction_does_not_advance():
    ch = ChallengeEngine(["TURN_LEFT"], 10)
    feed(ch, [neutral()] * 4 + [Pose(-0.5, 0.5, 0)] * 5)
    assert ch.status == "in_progress" and ch.index == 0


def test_skipping_neutral_is_not_enough():
    ch = ChallengeEngine(["TURN_LEFT"], 10)
    feed(ch, [Pose(0.5, 0.5, 0)] * 6)               # starts already turned: never calibrated / neutral
    assert ch.status == "in_progress"


def test_expires():
    ch = ChallengeEngine(["TURN_LEFT"], 0.01)
    time.sleep(0.03)
    ch.update(neutral())
    assert ch.status == "expired"


def test_pose_sign_convention():
    lm = np.array([[40, 50], [80, 50], [50, 70], [45, 90], [75, 90]], dtype=np.float32)   # nose shifted to image-left
    assert estimate_pose(lm).yaw < 0
