from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from api.config import settings

# create_async_engine: non-blocking database connection pool.
# pool_pre_ping=True: test connections before using them (handles DB restarts).
# echo=False: set True during development to see all SQL queries in terminal.
engine = create_async_engine(
    settings.database_url,
    pool_pre_ping=True,
    echo=settings.debug,
)

# async_sessionmaker: factory that creates AsyncSession objects.
# expire_on_commit=False: CRITICAL for async.
#   Normally SQLAlchemy expires ORM objects after commit so they reload
#   from DB on next access. In async, that reload is another async I/O
#   operation that requires an active session. expire_on_commit=False
#   means objects keep their data after commit without needing a new query.
AsyncSessionLocal = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


async def get_db() -> AsyncSession:
    """
    FastAPI dependency that provides a database session per request.
    Usage: db: AsyncSession = Depends(get_db)

    Commits on success, rolls back on any exception, always closes.
    This is the standard pattern for request-scoped database transactions.
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()