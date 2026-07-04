"""
API-level tests. Deliberately monkeypatch the audio probe and the Celery
dispatch so these run in CI without ffmpeg, Redis, or a downloaded Whisper
model on the box -- this is testing routing/validation/persistence, not the
transcription engine itself (see test_transcription.py for that).
"""
import io

import pytest
from fastapi.testclient import TestClient

from app.db import Base, engine
from app.main import app


@pytest.fixture(autouse=True)
def clean_db():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("app.main.probe_has_audio_stream", lambda path: True)
    monkeypatch.setattr("app.main.run_transcription_job.delay", lambda job_id: None)
    return TestClient(app)


def test_upload_returns_queued_job(client):
    response = client.post(
        "/v1/transcriptions",
        files={"file": ("sample.wav", io.BytesIO(b"fake-audio-bytes"), "audio/wav")},
    )

    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["job_id"]


def test_upload_rejects_non_audio_file(client, monkeypatch):
    monkeypatch.setattr("app.main.probe_has_audio_stream", lambda path: False)

    response = client.post(
        "/v1/transcriptions",
        files={"file": ("not_audio.txt", io.BytesIO(b"hello"), "text/plain")},
    )

    assert response.status_code == 400


def test_get_unknown_job_returns_404(client):
    response = client.get("/v1/transcriptions/does-not-exist")
    assert response.status_code == 404


def test_get_job_after_upload_reflects_queued_status(client):
    upload = client.post(
        "/v1/transcriptions",
        files={"file": ("sample.wav", io.BytesIO(b"fake-audio-bytes"), "audio/wav")},
    )
    job_id = upload.json()["job_id"]

    response = client.get(f"/v1/transcriptions/{job_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "queued"
