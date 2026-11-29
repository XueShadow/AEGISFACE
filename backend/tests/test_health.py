from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    j = client.get("/api/health").json()
    assert j["status"] == "ok"
    assert j["detector"] == "ready"
    assert j["pad_model"] in ("ready", "missing")      # weights are not bundled
    assert "challenge_required" in j and "pad_models" in j
