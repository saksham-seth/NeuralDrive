"""The platform's API without a database: what it refuses, and how."""
import os
import subprocess
import sys
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from api.config import settings
from api.database import get_db
from api.main import app
from api.models import Event

client = TestClient(app)


@pytest.fixture
def empty_db():
    """A database session that finds nothing."""
    async def session():
        yield AsyncMock(get=AsyncMock(return_value=None))
    app.dependency_overrides[get_db] = session
    yield
    app.dependency_overrides.clear()


def upload(name, content):
    return client.post('/videos/analyze', files={'file': (name, content, 'video/mp4')})


def test_health():
    r = client.get('/health')
    assert r.status_code == 200
    assert r.json()['status'] == 'ok' and 'version' in r.json()


@pytest.mark.parametrize('method, path', [
    ('get', '/videos/99999'), ('delete', '/videos/99999'), ('get', '/events/videos/99999'),
    ('get', '/analytics/timeline/99999'), ('get', '/jobs/job_99999_0123abcd'), ('get', '/jobs/no-such-job')])
def test_unknown_video_or_job_is_404(empty_db, method, path):
    assert getattr(client, method)(path).status_code == 404


@pytest.mark.parametrize('path', ['/videos?skip=-1', '/videos?limit=0', '/videos?limit=1000000', '/videos/99999999999',
                                  '/events?video_id=99999999999', '/events?severity=HIGH', '/events?event_type=X'])
def test_values_the_database_would_choke_on_are_422(empty_db, path):
    assert client.get(path).status_code == 422


def test_upload_wrong_extension(empty_db):
    r = upload('document.pdf', b'fake content')
    assert r.status_code == 400 and 'Unsupported' in r.json()['detail']


@pytest.mark.parametrize('content', [b'', b'not a video' * 100])
def test_upload_unreadable_video(empty_db, tmp_path, monkeypatch, content):
    monkeypatch.setattr(settings, 'uploads_dir', str(tmp_path))
    assert upload('clip.mp4', content).status_code == 400
    assert os.listdir(tmp_path) == []


def test_upload_too_large(empty_db, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, 'uploads_dir', str(tmp_path))
    monkeypatch.setattr(settings, 'max_video_size_mb', 1)
    assert upload('clip.mp4', b'x' * (1024 * 1024 + 1)).status_code == 413
    assert os.listdir(tmp_path) == []


def test_severity_is_stored_as_the_values_the_database_type_has():
    """It was sent as 'HIGH' to a Postgres type of 'low', 'medium', 'high', so every
    video with a warning failed. SQLite, used by the other tests, takes any string."""
    assert Event.__table__.c.severity.type.enums == ['low', 'medium', 'high']


def test_api_does_not_load_pytorch():
    code = "import sys, api.main; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, '-c', code], env={**os.environ, 'PYTHONPATH': 'platform'}).returncode == 0
