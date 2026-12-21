from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables.
    Pydantic-settings reads from a .env file in the project root automatically.

    Why pydantic-settings?
    - Type-validated config (DATABASE_URL must be a string, PORT must be an int)
    - Single source of truth for all config
    - Works identically in local dev (.env file) and production (real env vars)
    """

    # Database
    database_url: str = "postgresql+asyncpg://postgres:password@localhost:5432/neuraldrive"
    # Note: asyncpg driver for async FastAPI, psycopg2 for sync Celery worker

    # Redis / Celery
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # File storage
    uploads_dir: str = "uploads"
    max_video_size_mb: int = 500

    # API
    api_title: str = "NeuralDrive Platform API"
    api_version: str = "1.0.0"
    debug: bool = False

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


# Single shared instance imported everywhere
settings = Settings()