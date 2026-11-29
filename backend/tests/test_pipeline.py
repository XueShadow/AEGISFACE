import numpy as np
import pytest
from app.core.detector import Face
from app.core.liveness import EnsembleOutput
from app.core.pipeline import VerificationPipeline, UnknownSession
from app.core.session import SessionStore, same_subject


class FakeDetector:
    backend, has_landmarks = "fake", True
    def __init__(self): self.faces = []
    def detect(self, image): return self.faces


class FakeEnsemble:
    ready = True
    def __init__(self, score=0.97, dis=0.0): self.score, self.dis = score, dis
    def predict(self, image, box): return EnsembleOutput({"m": self.score}, self.score, self.dis)


def lm(yaw=0.0):
    # eyes at (80,90),(120,90); nose x shifted by yaw*iod(40); mouth at y=140
    return np.array([[80, 90], [120, 90], [100 + yaw * 40, 115], [85, 140], [115, 140]], dtype=np.float32)


def textured_image():
    rng = np.random.default_rng(0)
    return (rng.normal(128, 40, (300, 300, 3))).clip(0, 255).astype(np.uint8)


def make(require=False, score=0.97, dis=0.0, window=3):
    det, ens = FakeDetector(), FakeEnsemble(score, dis)
    store = SessionStore(60, 10, window, require, 1, 30)
    pipe = VerificationPipeline(det, ens, store, require_challenge=require)
    det.faces = [Face((60, 40, 120, 130), lm(), 0.99)]
    return pipe, det, store


def run(pipe, sid, n):
    out = None
    for _ in range(n):
        out = pipe.process(textured_image(), sid)
    return out


def test_live_after_window_without_challenge():
    pipe, det, store = make(require=False)
    s = store.create()
    assert run(pipe, s.id, 2)["result"] == "UNCERTAIN"
    assert run(pipe, s.id, 2)["result"] == "LIVE"


def test_spoof_is_decided_even_if_challenge_pending():
    pipe, det, store = make(require=True, score=0.02)
    s = store.create()
    assert run(pipe, s.id, 4)["result"] == "SPOOF"


def test_live_requires_challenge():
    from app.core.challenge import ChallengeEngine
    pipe, det, store = make(require=True)
    s = store.create()
    s.challenge = ChallengeEngine(["TURN_LEFT"], 30)
    out = run(pipe, s.id, 5)                          # frontal, passive OK, challenge not done
    assert out["result"] == "UNCERTAIN" and out["challenge"]["status"] == "in_progress"
    det.faces = [Face((60, 40, 120, 130), lm(0.5), 0.99)]
    run(pipe, s.id, 3)                                # turned: held
    det.faces = [Face((60, 40, 120, 130), lm(0), 0.99)]
    out = run(pipe, s.id, 5)
    assert out["challenge"]["status"] == "passed" and out["result"] == "LIVE"


def test_stateless_cannot_be_live_when_challenge_required():
    pipe, det, store = make(require=True)
    out = pipe.process(textured_image(), None)
    assert out["result"] == "UNCERTAIN" and "session" in out["reason"].lower()


def test_model_disagreement_withholds_evidence():
    pipe, det, store = make(require=False, dis=0.9)
    s = store.create()
    assert "disagree" in run(pipe, s.id, 1)["reason"]


def test_multiple_faces_reset_and_reject():
    pipe, det, store = make(require=False)
    s = store.create()
    run(pipe, s.id, 3)
    det.faces = [Face((10, 10, 100, 100), lm()), Face((150, 10, 100, 100), lm())]
    out = pipe.process(textured_image(), s.id)
    assert out["result"] == "UNCERTAIN" and "one face" in out["reason"] and len(s.temporal.scores) == 0


def test_subject_swap_restarts_session():
    pipe, det, store = make(require=False)
    s = store.create()
    run(pipe, s.id, 3)
    det.faces = [Face((300 - 90, 190, 90, 90), lm())]       # jumps far away and shrinks
    out = pipe.process(textured_image(), s.id)
    assert "Subject changed" in out["reason"]


def test_unknown_session():
    pipe, *_ = make()
    with pytest.raises(UnknownSession):
        pipe.process(textured_image(), "nope")


def test_same_subject_helper():
    assert same_subject((100, 100, 100, 100), (110, 105, 105, 100))
    assert not same_subject((100, 100, 100, 100), (600, 100, 100, 100))
