from fastapi.testclient import TestClient
from app.main import app
from app.core.decision import TemporalDecision

client = TestClient(app)

def test_history_endpoint():
    response = client.get("/api/history")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_temporal_decision_requires_consistent_live_frames():
    engine = TemporalDecision(window=5)
    decisions = [
        engine.add(score, 0.9, live_threshold=0.90, spoof_threshold=0.90)
        for score in (0.92, 0.93, 0.91, 0.94, 0.92)
    ]
    assert decisions[-1].result == "LIVE"

def test_temporal_decision_requires_consistent_spoof_frames():
    engine = TemporalDecision(window=5)
    decisions = [
        engine.add(score, 0.9, live_threshold=0.90, spoof_threshold=0.90)
        for score in (0.05, 0.06, 0.04, 0.07, 0.05)
    ]
    assert decisions[-1].result == "SPOOF"

def test_temporal_decision_resets_stale_evidence():
    engine = TemporalDecision(window=5)
    for score in (0.92, 0.93, 0.91, 0.94):
        engine.add(score, 0.9, live_threshold=0.90, spoof_threshold=0.90)
    engine.reset()
    result = engine.add(0.92, 0.9, live_threshold=0.90, spoof_threshold=0.90)
    assert result.result == "UNCERTAIN"
