from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from .config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def ensure_columns():
    """Tiny additive migration so a v0.1 database keeps working after upgrade."""
    insp = inspect(engine)
    if "verifications" not in insp.get_table_names():
        return
    have = {c["name"] for c in insp.get_columns("verifications")}
    wanted = {"session_id": "VARCHAR(64)", "challenge_status": "VARCHAR(20)", "latency_ms": "FLOAT", "details": "TEXT"}
    with engine.begin() as conn:
        for name, ddl in wanted.items():
            if name not in have:
                conn.execute(text(f"ALTER TABLE verifications ADD COLUMN {name} {ddl}"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
