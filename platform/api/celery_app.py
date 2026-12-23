"""
The Celery application: queue, result store and settings. Separate from
worker.py so that the API can queue jobs without loading PyTorch.
"""
from celery import Celery

from api.config import settings

PROCESS_VIDEO = "process_video"

celery_app = Celery(
    "neuraldrive",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
)
celery_app.conf.update(
    task_serializer    = "json",
    result_serializer  = "json",
    accept_content     = ["json"],
    task_track_started = True,
    # A job stays in the queue until it is done, so it is not lost if the
    # worker's machine goes down; one at a time, as each takes the whole GPU.
    task_acks_late     = True,
    worker_prefetch_multiplier = 1,
    broker_connection_retry_on_startup = True,
)
