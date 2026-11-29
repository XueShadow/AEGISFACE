import json
from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func
from sqlalchemy.orm import Session as DBSession

from . import config as C
from .core.detector import FaceDetector
from .core.liveness import PADEnsemble
from .core.pipeline import UnknownSession, VerificationPipeline
from .core.selftest import run_selftest
from .core.session import SessionStore
from .database import Base, SessionLocal, engine, ensure_columns, get_db
from .models import Verification
from .schemas import VerificationOut
from .security import admin_guard, client_ip, guard, is_secure, key_ok, limiter

Base.metadata.create_all(bind=engine)
ensure_columns()

app = FastAPI(title="AegisFace AI", version="0.2.1")
app.add_middleware(CORSMiddleware, allow_origins=C.CORS_ORIGINS, allow_credentials=False,
                   allow_methods=["GET", "POST", "DELETE"], allow_headers=["*"])


@app.middleware("http")
async def harden(request: Request, call_next):
    """Optional HTTPS enforcement plus conservative response headers (biometric results must not be cached)."""
    if C.REQUIRE_HTTPS and request.url.path != "/api/health" and not is_secure(request):
        return JSONResponse({"detail": "HTTPS is required."}, status_code=403)
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "DENY")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("Cache-Control", "no-store")
    if C.REQUIRE_HTTPS:
        resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return resp

detector = FaceDetector(C.DETECTOR_MODEL_PATH, C.DETECTOR_SCORE_THRESHOLD)
ensemble = PADEnsemble.from_config(C.WEIGHTS_DIR, C.PAD_MODELS, C.MODEL_PATH, C.LIVE_CLASS_INDEX,
                                   C.CALIBRATION_A, C.CALIBRATION_B)
selftest = run_selftest(ensemble, detector) if C.PAD_SELFTEST and ensemble.ready else None
if selftest is not None and selftest.status == "failed":      # fail closed: never serve scores from a model that mislabels the references
    ensemble.disable("Model self-test failed: " + selftest.detail)
store = SessionStore(C.SESSION_TTL_S, C.MAX_SESSIONS, C.TEMPORAL_WINDOW, C.REQUIRE_CHALLENGE,
                     C.CHALLENGE_STEPS, C.CHALLENGE_TIMEOUT_S, C.MAX_SESSIONS_PER_IP, C.SESSION_MAX_AGE_S)
pipeline = VerificationPipeline(detector, ensemble, store)


def purge_old(db: DBSession):
    if C.RETENTION_DAYS > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=C.RETENTION_DAYS)
        db.query(Verification).filter(Verification.created_at < cutoff).delete()
        db.commit()


with SessionLocal() as _db:
    purge_old(_db)


def decode(raw: bytes):
    if not raw or len(raw) > C.MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is empty or exceeds the upload limit.")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Image could not be decoded.")
    return image


def record(db: DBSession, out: dict) -> int:
    s = out["signals"]
    row = Verification(
        result=out["result"], live_score=out["live_score"], face_quality=out["face_quality"],
        reason=out["reason"][:300], session_id=out.get("session_id"),
        challenge_status=out["challenge"]["status"], latency_ms=out["latency_ms"],
        details=json.dumps({"models": s["models"], "passive": s["passive"], "issues": s["quality_issues"],
                            "disagreement": s["disagreement"], "detector": s["detector"]}))
    db.add(row)
    db.commit()
    db.refresh(row)
    return row.id


@app.get("/api/health")
def health():
    return {
        "status": "ok", "version": app.version,
        "detector": "ready", "detector_backend": detector.backend, "detector_note": detector.load_error,
        "landmarks": detector.has_landmarks,
        "pad_model": "ready" if ensemble.ready else "missing", "pad_models": ensemble.status(),
        "model_error": ensemble.load_error,
        "model_selftest": ({"status": selftest.status, "detail": selftest.detail, "members": selftest.members}
                           if selftest else {"status": "disabled" if not C.PAD_SELFTEST else "skipped"}),
        "calibrated": (C.CALIBRATION_A, C.CALIBRATION_B) != (1.0, 0.0),
        "https_required": C.REQUIRE_HTTPS,
        "challenge_required": C.REQUIRE_CHALLENGE, "auth_enabled": bool(C.API_KEY),
        "decision_thresholds": {"live": C.LIVE_THRESHOLD, "spoof": 1.0 - C.SPOOF_THRESHOLD},
        "active_sessions": len(store),
    }


@app.post("/api/session", dependencies=[Depends(guard)])
def create_session(request: Request):
    s = store.create(owner=client_ip(request))
    return {"session_id": s.id, "challenge": s.challenge.public() if s.challenge else None,
            "ttl_s": C.SESSION_TTL_S}


@app.post("/api/session/{sid}/restart", dependencies=[Depends(guard)])
def restart_session(sid: str):
    s = store.get(sid)
    if s is None:
        raise HTTPException(404, "Unknown or expired session.")
    store.restart(s)
    return {"session_id": s.id, "challenge": s.challenge.public() if s.challenge else None}


@app.post("/api/verify", dependencies=[Depends(guard)])
async def verify(frame: UploadFile = File(...), session_id: str | None = Form(None), db: DBSession = Depends(get_db)):
    if frame.content_type not in ("image/jpeg", "image/png", "image/webp"):
        raise HTTPException(415, "Upload a JPEG, PNG, or WebP frame.")
    image = decode(await frame.read())
    try:
        out = await run_in_threadpool(pipeline.process, image, session_id)
    except UnknownSession:
        raise HTTPException(404, "Unknown or expired session. Create a new one with POST /api/session.")
    out["id"] = record(db, out)
    return out


@app.websocket("/ws/verify")
async def ws_verify(ws: WebSocket, session_id: str | None = None):
    """Binary JPEG frames in, JSON results out. Auth via X-API-Key header when API_KEY is set
    (browsers cannot set headers on WebSockets; use the REST endpoints or a header-injecting proxy there)."""
    if not key_ok(ws.headers.get("x-api-key")):
        await ws.close(code=4401)
        return
    if C.REQUIRE_HTTPS and not is_secure(ws):
        await ws.close(code=4403)
        return
    await ws.accept()
    ip = client_ip(ws)
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            raw = msg.get("bytes")
            if raw is None:
                await ws.send_json({"error": "binary_frames_only"})
                continue
            if not limiter.allow(ip):
                await ws.send_json({"error": "rate_limited"})
                continue
            try:
                image = decode(raw)
                out = await run_in_threadpool(pipeline.process, image, session_id)
            except UnknownSession:
                await ws.send_json({"error": "unknown_session"})
                continue
            except HTTPException as exc:
                await ws.send_json({"error": exc.detail})
                continue
            with SessionLocal() as db:
                out["id"] = record(db, out)
            await ws.send_json(out)
    except WebSocketDisconnect:
        pass


@app.get("/api/history", response_model=list[VerificationOut], dependencies=[Depends(guard)])
def history(limit: int = 20, db: DBSession = Depends(get_db)):
    return db.query(Verification).order_by(Verification.id.desc()).limit(max(1, min(limit, 100))).all()


@app.get("/api/stats", dependencies=[Depends(guard)])
def stats(db: DBSession = Depends(get_db)):
    counts = dict(db.query(Verification.result, func.count()).group_by(Verification.result).all())
    total = sum(counts.values())
    avg = db.query(func.avg(Verification.latency_ms)).scalar()
    return {"total": total, "live": counts.get("LIVE", 0), "spoof": counts.get("SPOOF", 0),
            "uncertain": counts.get("UNCERTAIN", 0), "avg_latency_ms": round(avg, 1) if avg else None}


@app.delete("/api/history", dependencies=[Depends(admin_guard)])
def delete_history(db: DBSession = Depends(get_db)):
    n = db.query(Verification).delete()
    db.commit()
    return {"deleted": n}
