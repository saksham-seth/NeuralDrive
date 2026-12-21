from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock, MagicMock
from api.main import app
from api.database import get_db

client = TestClient(app)


class TestHealth:
    def test_health_returns_200(self):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_response_shape(self):
        r    = client.get("/health")
        body = r.json()
        assert "status" in body
        assert body["status"] == "ok"
        assert "version" in body


class TestVideoEndpoints:

    def test_upload_wrong_extension_returns_400(self):
        """Only video extensions should be accepted."""
        r = client.post(
            "/videos/analyze",
            files={"file": ("document.pdf", b"fake content", "application/pdf")},
        )
        assert r.status_code == 400
        assert "Unsupported" in r.json()["detail"]

    def test_get_nonexistent_video_returns_404(self):
        """
        We mock the database session to return None (video not found).
        This tests the 404 path without needing a real database.
        """
        async def mock_db():
            mock_session = AsyncMock()
            mock_session.get = AsyncMock(return_value=None)
            yield mock_session

        app.dependency_overrides[get_db] = mock_db
        try:
            r = client.get("/videos/99999")
            assert r.status_code == 404
        finally:
            app.dependency_overrides.clear()

    def test_delete_nonexistent_video_returns_404(self):
        async def mock_db():
            mock_session = AsyncMock()
            mock_session.get = AsyncMock(return_value=None)
            yield mock_session

        app.dependency_overrides[get_db] = mock_db
        try:
            r = client.delete("/videos/99999")
            assert r.status_code == 404
        finally:
            app.dependency_overrides.clear()


class TestJobEndpoints:

    def test_get_unknown_job(self):
        """
        An unrecognised job_id should return a response (not 500).
        Celery returns PENDING for unknown task IDs.
        """
        with patch("api.routers.jobs.celery_app") as mock_celery:
            mock_result        = MagicMock()
            mock_result.state  = "PENDING"
            mock_result.info   = None
            mock_result.result = None
            mock_celery.AsyncResult.return_value = mock_result

            r = client.get("/jobs/nonexistent-job-id")
            assert r.status_code == 200
            assert r.json()["status"] in ("pending", "processing", "complete", "failed")