import enum

from pydantic import BaseModel, ConfigDict
from sqlalchemy import Column, DateTime, Enum, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db import Base


class JobStatus(str, enum.Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TranscriptionJob(Base):
    __tablename__ = "transcription_jobs"

    id = Column(String, primary_key=True)
    original_filename = Column(String, nullable=False)
    audio_path = Column(String, nullable=False)
    status = Column(Enum(JobStatus), default=JobStatus.QUEUED, nullable=False)
    language = Column(String, nullable=True)
    error = Column(Text, nullable=True)
    attempts = Column(Integer, default=0, nullable=False)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    segments = relationship("TranscriptSegment", back_populates="job", cascade="all, delete-orphan")


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String, ForeignKey("transcription_jobs.id"), nullable=False, index=True)
    start = Column(Float, nullable=False)
    end = Column(Float, nullable=False)
    text = Column(Text, nullable=False)

    job = relationship("TranscriptionJob", back_populates="segments")


# ---- Pydantic response schemas ----

class SegmentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    start: float
    end: float
    text: str


class JobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    status: JobStatus
    original_filename: str
    language: str | None = None
    error: str | None = None
    segments: list[SegmentOut] = []


class JobCreatedOut(BaseModel):
    job_id: str
    status: JobStatus
