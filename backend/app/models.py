from datetime import datetime, timezone
from sqlalchemy import String, Float, DateTime, Integer, Text
from sqlalchemy.orm import Mapped, mapped_column
from .database import Base


class Verification(Base):
    __tablename__ = "verifications"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    result: Mapped[str] = mapped_column(String(20), index=True)
    live_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    face_quality: Mapped[float] = mapped_column(Float, default=0.0)
    reason: Mapped[str] = mapped_column(String(300))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    # v0.2 audit fields (metadata only - never images)
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    challenge_status: Mapped[str | None] = mapped_column(String(20), nullable=True)
    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    details: Mapped[str | None] = mapped_column(Text, nullable=True)
