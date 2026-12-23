"""
The platform against a real Postgres: upload, job, results, deletion. The networks
are replaced by made-up results and the queue by a direct call. Needs an empty
database, which it fills and clears:

    PLATFORM_TEST_DB=postgresql+asyncpg://user:password@localhost:5432/test pytest tests/test_platform_db.py
"""
import os

import cv2
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get('PLATFORM_TEST_DB'), reason='PLATFORM_TEST_DB is not set')

CAR = {'class_name': 'car', 'confidence': 0.9, 'track_id': 3, 'world_x': 0.2, 'world_z': 14.0}
RESULTS = [{'detections': [CAR], 'fcw': {'level': 'warning' if 10 <= i < 20 else 'clear',
                                         'ttc_s': np.float64(1.2) if 10 <= i < 20 else None}} for i in range(30)]


@pytest.fixture(scope='module')
def client():
    from alembic import command
    from alembic.config import Config
    from fastapi.testclient import TestClient
    from api.main import app
    config = Config('platform/alembic.ini')
    command.upgrade(config, 'head')
    command.downgrade(config, 'base')                   # the migrations also run backwards
    command.upgrade(config, 'head')
    command.check(config)                               # and end at the models' tables
    with TestClient(app) as c:                          # one event loop for the connection pool
        yield c
    command.downgrade(config, 'base')


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / 'clip.mp4')
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (64, 32))
    for _ in range(5):
        out.write(np.zeros((32, 64, 3), np.uint8))
    out.release()
    return path


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    """Runs a queued job at once, as an idle worker would. Returns the jobs' return values."""
    import api.worker as worker
    from api.celery_app import celery_app
    from api.config import settings
    monkeypatch.setattr(settings, 'uploads_dir', str(tmp_path / 'uploads'))
    monkeypatch.setattr(worker, '_get_drive_engine', lambda: None)
    done = []

    def send_task(name, args, task_id, **_):
        assert name == worker.process_video_task.name
        done.append(worker.process_video_task.apply(args=args, task_id=task_id).result)
    monkeypatch.setattr(celery_app, 'send_task', send_task)
    return done


def results(monkeypatch, make):
    monkeypatch.setattr('inference.video.process_video', make)


def upload(client, clip):
    with open(clip, 'rb') as f:
        return client.post('/videos/analyze', files={'file': ('drive.mp4', f, 'video/mp4')})


def test_upload_to_results_to_deletion(client, clip, jobs, monkeypatch):
    def process(path, engine, progress_callback):
        progress_callback(1, 30)
        return RESULTS, 30.0, 3
    results(monkeypatch, process)
    r = upload(client, clip)
    assert r.status_code == 202
    vid, job = r.json()['video_id'], r.json()['job_id']
    # The worker found the video: it is in the database before the job is queued
    assert jobs == [{'video_id': vid, 'frames': 30, 'events_found': 1, 'status': 'complete'}]
    assert client.get(f'/jobs/{job}').json() == {'job_id': job, 'status': 'complete', 'video_id': vid,
                                                 'progress': 100, 'error': None}

    video = client.get(f'/videos/{vid}').json()
    assert (video['total_frames'], video['total_detections'], video['event_count']) == (30, 30, 1)
    assert (video['duration_s'], video['min_ttc_s'], video['warning_frame_share']) == (3.0, 1.2, 0.333)
    assert video['created_at'].endswith('Z') and video['created_at'] <= video['processed_at']

    events = client.get('/events', params={'severity': 'high', 'video_id': vid}).json()
    assert [(e['event_type'], e['start_s'], e['end_s'], e['duration_s']) for e in events] == [('FCW_WARNING', 1.0, 2.0, 1.0)]
    assert client.get(f'/events/videos/{vid}').json() == events
    assert client.get('/analytics').json()['events_by_type']['FCW_WARNING'] == 1
    timeline = client.get(f'/analytics/timeline/{vid}').json()
    assert timeline[10] == {'t': 1.0, 'fcw_level': 'warning', 'ttc_s': 1.2}

    # The queue may deliver a job twice; the results are stored once
    from api.worker import process_video_task
    process_video_task.apply(args=[vid, 'unused'])
    assert client.get(f'/videos/{vid}').json()['total_frames'] == 30

    from api.config import settings
    assert len(os.listdir(settings.uploads_dir)) == 1
    assert client.delete(f'/videos/{vid}').status_code == 204
    assert client.get(f'/videos/{vid}').status_code == 404
    assert client.get('/events').json() == [] and os.listdir(settings.uploads_dir) == []


def test_failed_job_says_so_without_internals(client, clip, jobs, monkeypatch):
    def process(path, engine, progress_callback):
        raise FileNotFoundError(f'Cannot open video: {path}')
    results(monkeypatch, process)
    r = upload(client, clip).json()
    status = client.get(f"/jobs/{r['job_id']}").json()
    assert (status['status'], status['error']) == ('failed', 'The video could not be read.')


def test_job_whose_process_was_killed_is_failed(client, clip, jobs, monkeypatch):
    from billiard.exceptions import WorkerLostError
    from api.celery_app import celery_app
    from api.worker import mark_failed, process_video_task
    monkeypatch.setattr(celery_app, 'send_task', lambda *a, **k: None)
    r = upload(client, clip).json()
    assert client.get(f"/jobs/{r['job_id']}").json()['status'] == 'pending'
    mark_failed(sender=process_video_task, exception=WorkerLostError('killed'), args=[r['video_id'], 'x'])
    status = client.get(f"/jobs/{r['job_id']}").json()
    assert status['status'] == 'failed' and 'worker stopped' in status['error']


def test_video_deleted_while_it_is_processed(client, clip, jobs, monkeypatch):
    def process(path, engine, progress_callback):
        from api.models import Video
        from api.worker import SyncSession
        with SyncSession() as db:
            db.delete(db.query(Video).filter(Video.file_path == path).one())
            db.commit()
        return RESULTS, 30.0, 3
    results(monkeypatch, process)
    r = upload(client, clip).json()
    assert jobs == [{'video_id': r['video_id'], 'status': 'deleted'}]
    assert client.get(f"/jobs/{r['job_id']}").status_code == 404


def test_queue_down_leaves_nothing_behind(client, clip, jobs, monkeypatch):
    from kombu.exceptions import OperationalError
    from api.celery_app import celery_app
    from api.config import settings

    def send_task(*a, **k):
        raise OperationalError('connection refused')
    monkeypatch.setattr(celery_app, 'send_task', send_task)
    before = len(client.get('/videos').json())
    assert upload(client, clip).status_code == 503
    assert len(client.get('/videos').json()) == before and os.listdir(settings.uploads_dir) == []
