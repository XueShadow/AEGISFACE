import base64
import binascii
from datetime import timezone
from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
import cv2
import numpy as np

from .config import CORS_ORIGINS, MODEL_PATH, LIVE_CLASS_INDEX, LIVE_THRESHOLD, SPOOF_THRESHOLD, TEMPORAL_WINDOW, MAX_IMAGE_BYTES
from .database import Base, engine, get_db
from .models import Verification
from .schemas import VerificationOut
from .core.detector import FaceDetector
from .core.liveness import AntiSpoofModel
from .core.decision import evaluate, TemporalDecision

Base.metadata.create_all(bind=engine)
app = FastAPI(title="AegisFace AI", version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS,
    allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"]
)
detector = FaceDetector()
pad_model = AntiSpoofModel(MODEL_PATH, LIVE_CLASS_INDEX)
temporal_decision = TemporalDecision(TEMPORAL_WINDOW)

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "detector": "ready",
        "pad_model": "ready" if pad_model.ready else "missing",
        "model_error": pad_model.load_error,
        "decision_thresholds": {"live": LIVE_THRESHOLD, "spoof": 1.0 - SPOOF_THRESHOLD}
    }

@app.post("/api/verify")
async def verify(frame: UploadFile = File(...), db: Session = Depends(get_db)):
    if frame.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP frame.")
    raw = await frame.read()
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is empty or exceeds the upload limit.")
    arr = np.frombuffer(raw, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Image could not be decoded.")
    h, w = image.shape[:2]
    if w > 1920 or h > 1920:
        scale = 1920 / max(w, h)
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    boxes = detector.detect(image)
    if len(boxes) == 0:
        temporal_decision.reset()
        result, score, quality, reason = "UNCERTAIN", None, 0.0, "No face detected."
        box = None
    elif len(boxes) > 1:
        temporal_decision.reset()
        result, score, quality, reason = "UNCERTAIN", None, 0.0, "More than one face detected; use a single face."
        box = None
    else:
        box = boxes[0]
        decision = evaluate(image, box, detector, pad_model, LIVE_THRESHOLD, SPOOF_THRESHOLD)
        if decision.live_score is not None:
            temporal = temporal_decision.add(
                decision.live_score, decision.quality, LIVE_THRESHOLD, SPOOF_THRESHOLD
            )
            result, score, quality, reason = temporal.result, temporal.live_score, temporal.quality, temporal.reason
        else:
            temporal_decision.reset()
            result, score, quality, reason = decision.result, decision.live_score, decision.quality, decision.reason

    row = Verification(result=result, live_score=score, face_quality=quality, reason=reason)
    db.add(row)
    db.commit()
    db.refresh(row)
    return {
        "id": row.id, "result": result, "live_score": score,
        "face_quality": quality, "reason": reason,
        "face_box": box, "model_ready": pad_model.ready
    }

@app.get("/api/history", response_model=list[VerificationOut])
def history(limit: int = 20, db: Session = Depends(get_db)):
    limit = max(1, min(limit, 100))
    return db.query(Verification).order_by(Verification.id.desc()).limit(limit).all()

@app.get("/api/stats")
def stats(db: Session = Depends(get_db)):
    rows = db.query(Verification).all()
    return {
        "total": len(rows),
        "live": sum(r.result == "LIVE" for r in rows),
        "spoof": sum(r.result == "SPOOF" for r in rows),
        "uncertain": sum(r.result == "UNCERTAIN" for r in rows)
    }
