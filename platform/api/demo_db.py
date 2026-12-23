import os
from sqlalchemy import create_engine, event as sa_event, text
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


def _stale_tables() -> list[str]:
    """Tables in the file whose columns differ from the models: create_all()
    never alters an existing table, so these would fail on every insert."""
    from sqlalchemy import inspect
    from api.models.base import Base
    insp = inspect(engine)
    return [name for name, table in Base.metadata.tables.items()
            if insp.has_table(name)
            and {c['name'] for c in insp.get_columns(name)} != {c.name for c in table.columns}]


def init_demo_db() -> None:
    """
    Create all tables if they don't exist.
    Called once at app startup.

    We use create_all() instead of Alembic here because:
    1. SQLite doesn't support ALTER TABLE for many operations anyway
    2. The demo database is ephemeral: if the schema changed, the old file is
       moved aside to <file>.old-schema (kept, not deleted) and a new one made
    3. Alembic migrations are for the production PostgreSQL database only
    """
    from api.models.base import Base
    import api.models  # noqa: F401 — registers all model classes
    stale = _stale_tables()
    if stale:
        engine.dispose()
        for suffix in ('', '-wal', '-shm'):
            if os.path.exists(_DB_FILE + suffix):
                os.replace(_DB_FILE + suffix, _DB_FILE + '.old-schema' + suffix)
        print(f"Demo database schema changed ({', '.join(stale)}): "
              f"moved the old file to {_DB_FILE}.old-schema")
    Base.metadata.create_all(engine)
    with engine.begin() as con:        # files written before 2026-12-23 hold 'HIGH', not 'high'
        con.execute(text("UPDATE events SET severity = lower(severity)"))
