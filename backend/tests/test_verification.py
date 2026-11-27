from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_history_endpoint():
    response = client.get("/api/history")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
