from __future__ import annotations
import time
import cv2
import numpy as np
from .. import config as C
from .decision import Decision
from .passive import analyze_passive
from .pose import estimate_pose
from .quality import assess_quality
from .session import Session, SessionStore, same_subject

FRONTAL_YAW = 0.25
FRONTAL_PITCH = 0.20


class UnknownSession(Exception):
    pass


class VerificationPipeline:
    """detect -> track -> challenge -> quality gate -> PAD ensemble + passive cues -> temporal vote -> policy."""
    def __init__(self, detector, ensemble, store: SessionStore, *, live_t=C.LIVE_THRESHOLD, spoof_t=C.SPOOF_THRESHOLD,
                 min_face=C.MIN_FACE_SIZE, min_quality=C.MIN_QUALITY, passive_weight=C.PASSIVE_WEIGHT,
                 disagreement_limit=C.MODEL_DISAGREEMENT_LIMIT, require_challenge=C.REQUIRE_CHALLENGE):
        self.detector, self.ensemble, self.store = detector, ensemble, store
        self.live_t, self.spoof_t, self.min_face, self.min_quality = live_t, spoof_t, min_face, min_quality
        self.passive_weight, self.disagreement_limit = passive_weight, disagreement_limit
        self.require_challenge = require_challenge

    # ------------------------------------------------------------------
    @staticmethod
    def prepare(image: np.ndarray, max_side: int = 1920) -> np.ndarray:
        h, w = image.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            image = cv2.resize(image, (int(w * s), int(h * s)))
        return image

    def process(self, image: np.ndarray, session_id: str | None = None) -> dict:
        t0 = time.perf_counter()
        image = self.prepare(image)
        session = None
        if session_id:
            session = self.store.get(session_id)
            if session is None:
                raise UnknownSession(session_id)
        if session is not None:
            with session.lock:
                out = self._run(image, session)
        else:
            out = self._run(image, None)
        out["session_id"] = session.id if session else None
        out["image_size"] = [image.shape[1], image.shape[0]]
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return out

    # ------------------------------------------------------------------
    def _base(self, session: Session | None, result, score, quality, reason, **extra):
        ch = session.challenge.public() if (session and session.challenge) else {
            "required": self.require_challenge and session is None, "status": "none", "steps": [], "index": 0,
            "total": 0, "current": None, "instruction": None, "remaining_s": 0.0, "neutral_ok": False}
        d = {
            "result": result, "live_score": score, "face_quality": quality, "reason": reason,
            "face_box": None, "landmarks": None, "model_ready": self.ensemble.ready,
            "signals": {"models": {}, "disagreement": 0.0, "passive": None, "quality_issues": [],
                        "pose": None, "detector": self.detector.backend},
            "challenge": ch, "trace": list(session.trace) if session else [],
        }
        d.update(extra)
        return d

    def _run(self, image, session: Session | None) -> dict:
        faces = self.detector.detect(image)
        if session:
            session.frames += 1
        if len(faces) == 0:
            if session:
                session.temporal.reset()
                if session.challenge:
                    session.challenge.update(None)
            return self._base(session, "UNCERTAIN", None, 0.0, "No face detected.")
        if len(faces) > 1:
            if session:
                self._restart(session)
            return self._base(session, "UNCERTAIN", None, 0.0, "More than one face detected; use a single face.")

        face = faces[0]
        box = face.box
        note = ""
        if session:
            if session.last_box is not None and not same_subject(session.last_box, box):
                self._restart(session)
                note = (" Subject changed - challenge restarted." if self.require_challenge
                        else " Subject changed - evidence window reset.")
            session.last_box = box

        pose = estimate_pose(face.landmarks)
        if session and session.challenge:
            session.challenge.update(pose)
        base_pitch = session.challenge.base_pitch if (session and session.challenge) else 0.5
        frontal = True if pose is None else (abs(pose.yaw) < FRONTAL_YAW and abs(pose.pitch - base_pitch) < FRONTAL_PITCH)

        quality = assess_quality(image, box, self.min_face)
        pose_d = None if pose is None else {"yaw": round(pose.yaw, 3), "pitch": round(pose.pitch, 3), "roll": round(pose.roll, 1)}
        extra = dict(face_box=list(box), landmarks=None if face.landmarks is None else face.landmarks.round(1).tolist())

        def finish(result, score, reason, models=None, dis=0.0, passive=None):
            d = self._base(session, result, score, quality.score, reason + note, **extra)
            d["signals"].update({"models": models or {}, "disagreement": round(dis, 3), "passive": passive,
                                 "quality_issues": quality.issues, "pose": pose_d})
            return d

        if not self.ensemble.ready:
            return finish("UNCERTAIN", None, "Anti-spoof model is not installed or failed to load.")
        if self.require_challenge and session and not self.detector.has_landmarks:
            return finish("UNCERTAIN", None, "Head-pose challenges need the YuNet landmark detector (see models/MODEL_SETUP.md).")
        if not frontal:
            return finish("UNCERTAIN", session.temporal.scores[-1] if session and session.temporal.scores else None,
                          "Head turned - complete the prompt, then face the camera.")
        if quality.score < self.min_quality or any(i.startswith(("face too small", "image blurry", "too dark", "overexposed")) for i in quality.issues):
            if session:
                session.temporal.reset()
            return finish("UNCERTAIN", None, "Capture quality insufficient: " + ", ".join(quality.issues or ["low quality"]) + ".")

        out = self.ensemble.predict(image, box)
        if out is None:
            return finish("UNCERTAIN", None, "Model output could not be interpreted.")
        passive = analyze_passive(image, box)
        fused = round(out.mean * (1.0 - self.passive_weight * passive.risk), 4)
        pd = {"moire": passive.moire, "glare": passive.glare, "risk": passive.risk}
        if session:
            session.trace.append(fused)
        if out.disagreement > self.disagreement_limit:
            return finish("UNCERTAIN", fused, "PAD models disagree strongly; evidence withheld.", out.scores, out.disagreement, pd)

        if session is None:                                  # stateless single-frame mode
            d = self._single_frame(fused, quality.score)
            return finish(d.result, d.live_score, d.reason, out.scores, out.disagreement, pd)

        d = session.temporal.add(fused, quality.score, self.live_t, self.spoof_t)
        result, reason = d.result, d.reason
        ch = session.challenge
        if result == "LIVE" and ch is not None and ch.status != "passed":
            result = "UNCERTAIN"
            reason = ("Passive check passed. Challenge: " + (ch.public()["instruction"] or "")
                      if ch.status == "in_progress" else "Challenge expired - restart the session.")
        res = finish(result, d.live_score, reason, out.scores, out.disagreement, pd)
        res["trace"] = list(session.trace)
        return res

    def _single_frame(self, score, quality) -> Decision:
        if score <= 1.0 - self.spoof_t:
            return Decision("SPOOF", score, quality, "Single-frame PAD indicates a possible presentation attack.")
        if score >= self.live_t:
            if self.require_challenge:
                return Decision("UNCERTAIN", score, quality, "Single frame looks live, but a session with a challenge is required (POST /api/session).")
            return Decision("LIVE", score, quality, "Single-frame PAD classified this frame as live.")
        return Decision("UNCERTAIN", score, quality, "Model confidence is within the uncertainty band.")

    def _restart(self, session: Session):
        session.temporal.reset()
        session.challenge = self.store.new_challenge()
        session.last_box = None
        session.trace.clear()
