import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.audio import probe_has_audio_stream
from app.db import get_db, init_db
from app.models import JobCreatedOut, JobOut, JobStatus, TranscriptionJob
from app.storage import storage
from app.tasks import run_transcription_job


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(title="Transcription Service", version="1.0.0", lifespan=lifespan)


@app.post("/v1/transcriptions", response_model=JobCreatedOut, status_code=202)
async def create_transcription(file: UploadFile, db: Session = Depends(get_db)):
    if not file.filename:
        raise HTTPException(400, "No file provided")

    job_id = str(uuid.uuid4())
    stored_path = storage.save(job_id, file.filename, file.file)

    if not probe_has_audio_stream(stored_path):
        raise HTTPException(400, "Uploaded file does not contain a decodable audio stream")

    job = TranscriptionJob(
        id=job_id,
        original_filename=file.filename,
        audio_path=stored_path,
        status=JobStatus.QUEUED,
    )
    db.add(job)
    db.commit()

    run_transcription_job.delay(job_id)

    return JobCreatedOut(job_id=job_id, status=JobStatus.QUEUED)


@app.get("/v1/transcriptions/{job_id}", response_model=JobOut)
def get_transcription(job_id: str, db: Session = Depends(get_db)):
    job = db.get(TranscriptionJob, job_id)
    if job is None:
        raise HTTPException(404, "Job not found")
    return job
