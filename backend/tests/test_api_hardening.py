import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
os.environ.setdefault("DATABASE_URL", f"sqlite:///{tempfile.mkdtemp()}/test.db")
os.environ.setdefault("RATE_LIMIT_PER_MIN", "100000")
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app import config as C
from app.main import app

client = TestClient(app)


def jpeg():
    return cv2.imencode(".jpg", np.random.default_rng(1).integers(0, 255, (240, 320, 3), dtype=np.uint8))[1].tobytes()


def test_security_headers_present():
    r = client.get("/api/health")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store" and r.headers["x-frame-options"] == "DENY"


def test_health_reports_selftest_and_https_flags():
    h = client.get("/api/health").json()
    assert "model_selftest" in h and "calibrated" in h and "https_required" in h and h["version"] == "0.2.1"


def test_https_enforced_when_required(monkeypatch):
    monkeypatch.setattr(C, "REQUIRE_HTTPS", True)
    assert client.get("/api/health").status_code == 200                   # health stays reachable for probes
    assert client.post("/api/session").status_code == 403
    https = TestClient(app, base_url="https://testserver")
    assert https.post("/api/session").status_code == 200
    assert "strict-transport-security" in https.get("/api/health").headers


def test_websocket_text_frame_does_not_crash_the_socket():
    sid = client.post("/api/session").json()["session_id"]
    with client.websocket_connect(f"/ws/verify?session_id={sid}") as ws:
        ws.send_text("hello")
        assert ws.receive_json() == {"error": "binary_frames_only"}
        ws.send_bytes(jpeg())                                             # connection still usable
        assert ws.receive_json()["session_id"] == sid


def test_websocket_garbage_and_unknown_session():
    with client.websocket_connect("/ws/verify?session_id=nope") as ws:
        ws.send_bytes(b"not an image")
        assert "error" in ws.receive_json()
        ws.send_bytes(jpeg())
        assert ws.receive_json() == {"error": "unknown_session"}
