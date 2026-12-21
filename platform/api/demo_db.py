import os
from sqlalchemy import create_engine, event as sa_event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# HuggingFace persistent storage lives at /data/.
# Fall back to local file for development.
_DB_FILE = os.environ.get('DEMO_DB_PATH', 'neuraldrive_demo.db')
_DB_URL  = f'sqlite:///{_DB_FILE}'

# StaticPool: single connection shared across all uses.
# Safe for single-process Gradio. check_same_thread=False because
# Gradio event handlers may run on different threads.
engine = create_engine(
    _DB_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)

# Enable WAL journal mode: allows concurrent reads while writing.
# Without this, a write blocks all reads and the UI can stall.
@sa_event.listens_for(engine, "connect")
def _set_wal_mode(dbapi_con, _):
    dbapi_con.execute("PRAGMA journal_mode=WAL")

SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


def init_demo_db() -> None:
    """
    Create all tables if they don't exist.
    Called once at app startup.

    We use create_all() instead of Alembic here because:
    1. SQLite doesn't support ALTER TABLE for many operations anyway
    2. The demo database is ephemeral — if the schema changes, delete the file
    3. Alembic migrations are for the production PostgreSQL database only
    """
    from api.models.base import Base
    import api.models  # noqa: F401 — registers all model classes
    Base.metadata.create_all(engine)