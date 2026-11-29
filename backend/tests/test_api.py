import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def jpeg():
    img = np.random.default_rng(1).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_session_and_verify_roundtrip():
    s = client.post("/api/session").json()
    assert s["session_id"]
    r = client.post("/api/verify", files={"frame": ("f.jpg", jpeg(), "image/jpeg")}, data={"session_id": s["session_id"]})
    assert r.status_code == 200
    j = r.json()
    assert j["result"] == "UNCERTAIN" and j["session_id"] == s["session_id"] and "challenge" in j and j["id"] > 0


def test_unknown_session_404():
    r = client.post("/api/verify", files={"frame": ("f.jpg", jpeg(), "image/jpeg")}, data={"session_id": "bad"})
    assert r.status_code == 404


def test_rejects_bad_type_and_garbage():
    assert client.post("/api/verify", files={"frame": ("f.txt", b"x", "text/plain")}).status_code == 415
    assert client.post("/api/verify", files={"frame": ("f.jpg", b"notanimage", "image/jpeg")}).status_code == 400


def test_restart_and_stats_history():
    s = client.post("/api/session").json()["session_id"]
    assert client.post(f"/api/session/{s}/restart").status_code == 200
    assert client.post("/api/session/zzz/restart").status_code == 404
    assert "avg_latency_ms" in client.get("/api/stats").json()
    assert isinstance(client.get("/api/history").json(), list)


def test_delete_history_needs_api_key():
    assert client.delete("/api/history").status_code == 403       # no API_KEY configured in tests


def test_websocket_roundtrip():
    sid = client.post("/api/session").json()["session_id"]
    with client.websocket_connect(f"/ws/verify?session_id={sid}") as ws:
        ws.send_bytes(jpeg())
        j = ws.receive_json()
        assert j["session_id"] == sid and "result" in j
