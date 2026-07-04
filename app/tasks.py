from celery import Celery
from celery.utils.log import get_task_logger

from app.audio import UnsupportedAudioError
from app.config import settings
from app.db import SessionLocal
from app.models import JobStatus, TranscriptSegment, TranscriptionJob
from app.transcription import transcribe_file

logger = get_task_logger(__name__)

celery_app = Celery("transcriber", broker=settings.redis_url, backend=settings.redis_url)
celery_app.conf.update(
    task_acks_late=True,          # redeliver the job if the worker process dies mid-task
    worker_prefetch_multiplier=1,  # don't let one worker hoard multiple long jobs
    beat_schedule={
        "reconcile-stuck-jobs": {
            "task": "app.tasks.reconcile_stuck_jobs",
            "schedule": 60.0,
        },
    },
)


@celery_app.task(
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    max_retries=3,
)
def run_transcription_job(self, job_id: str):
    db = SessionLocal()
    try:
        job = db.get(TranscriptionJob, job_id)
        if job is None:
            logger.warning("Job %s not found, skipping", job_id)
            return

        job.status = JobStatus.PROCESSING
        job.attempts += 1
        db.commit()

        try:
            result = transcribe_file(job.audio_path)
        except UnsupportedAudioError as exc:
            # Not retryable -- the file itself is bad, retrying won't fix it.
            job.status = JobStatus.FAILED
            job.error = str(exc)
            db.commit()
            return

        job.language = result["language"]
        job.status = JobStatus.COMPLETED
        job.error = None
        for seg in result["segments"]:
            db.add(TranscriptSegment(job_id=job.id, start=seg["start"], end=seg["end"], text=seg["text"]))
        db.commit()

    except Exception as exc:
        db.rollback()
        job = db.get(TranscriptionJob, job_id)
        if job and self.request.retries >= self.max_retries:
            # Retries exhausted -- park it in "failed" so it surfaces to
            # monitoring instead of disappearing into Celery's own dead-letter
            # handling where nobody's looking for it.
            job.status = JobStatus.FAILED
            job.error = f"Failed after {self.request.retries + 1} attempts: {exc}"
            db.commit()
        raise
    finally:
        db.close()


@celery_app.task
def reconcile_stuck_jobs():
    """
    Runs every minute via Celery beat. Catches the case a plain retry policy
    can't: a worker that dies mid-job leaves it stuck in PROCESSING forever
    since no exception was ever raised to trigger a retry. Anything that's
    been "processing" for more than 10 minutes is almost certainly orphaned.
    """
    from datetime import datetime, timedelta, timezone

    db = SessionLocal()
    try:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=10)
        stuck_jobs = (
            db.query(TranscriptionJob)
            .filter(TranscriptionJob.status == JobStatus.PROCESSING, TranscriptionJob.updated_at < cutoff)
            .all()
        )
        for job in stuck_jobs:
            logger.warning("Re-queuing orphaned job %s", job.id)
            job.status = JobStatus.QUEUED
            db.commit()
            run_transcription_job.delay(job.id)
    finally:
        db.close()
