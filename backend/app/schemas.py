from datetime import datetime
from pydantic import BaseModel, ConfigDict


class VerificationOut(BaseModel):
    id: int
    result: str
    live_score: float | None
    face_quality: float
    reason: str
    created_at: datetime
    session_id: str | None = None
    challenge_status: str | None = None
    latency_ms: float | None = None
    model_config = ConfigDict(from_attributes=True)
