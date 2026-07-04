"""
Entrypoint for the Celery worker process. Run with:
    celery -A worker.celery_app worker --loglevel=info --beat
"""
from app.db import init_db
from app.tasks import celery_app

init_db()

__all__ = ["celery_app"]
