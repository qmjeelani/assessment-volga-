# Transcription Service

A small service that accepts an audio file, transcribes it to text with
per-segment timestamps, and handles the messier realities of doing that in
production: mixed input formats, long files, concurrent uploads, and jobs
that fail partway through.

## Architecture

```
Client
  │  POST /v1/transcriptions (multipart file)
  ▼
FastAPI (app/main.py)
  │  1. probe file with ffprobe, reject anything without a decodable audio stream
  │  2. save to storage (app/storage.py)
  │  3. write a "queued" job row (app/models.py)
  │  4. enqueue a Celery task, return 202 + job_id immediately
  ▼
Redis (broker)
  ▼
Celery worker (app/tasks.py)
  │  1. mark job "processing"
  │  2. normalize audio to 16kHz mono WAV (app/audio.py, via ffmpeg)
  │  3. split on silence with WebRTC VAD, cap chunks at 30s (app/audio.py)
  │  4. transcribe each chunk with faster-whisper (app/transcription.py)
  │  5. stitch chunk-relative timestamps back into one timeline
  │  6. persist segments, mark job "completed" (or "failed" with a reason)
  ▼
SQLite/Postgres (jobs + segments)
  ▲
  │  GET /v1/transcriptions/{job_id}  ← client polls or a webhook fires
```

The upload endpoint never does any CPU-heavy work inline -- it validates,
persists, and hands off. That's the single decision that makes the rest of
the design (concurrency, retries, long files) fall out naturally rather than
needing separate special-casing for each.

## Design decisions

**Why normalize every input format up front instead of branching per
format?** ffmpeg already knows how to decode virtually anything (WAV, MP3,
M4A, OGG, FLAC...). Rather than writing format-specific handling, every file
gets transcoded to one canonical form (16kHz mono PCM WAV, matching what
Whisper was trained on) before it touches any downstream logic. Adding
support for a new input format later is a non-event -- ffmpeg already
handles it, nothing else needs to change.

**Why VAD-based chunking instead of fixed-interval splitting?** Splitting a
long file every N seconds will, sooner or later, cut a word in half right at
the boundary, which shows up as garbled or missing text in the transcript.
Running WebRTC VAD over the audio first and splitting at actual silence
means chunk boundaries land between words, not through them. Chunks are
still capped at 30 seconds even if a silence gap doesn't show up, so a
single long uninterrupted monologue doesn't produce one giant chunk.

**Why Celery + Redis instead of a background thread or FastAPI
`BackgroundTasks`?** `BackgroundTasks` runs in the same process as the API
server -- a spike in transcription jobs would compete with the API for CPU
and could take the whole service down with it. A separate worker pool means
the API stays responsive under load, workers can be scaled independently,
and `task_acks_late=True` means a job survives a worker crash (it gets
redelivered to another worker rather than silently disappearing).

**Why track job status explicitly instead of just returning success/failure
per request?** Because transcription is async by nature, there's no single
request to succeed or fail against. A `queued → processing → completed |
failed` state machine on the job row is what makes polling, retries, and
the stuck-job reconciliation task all possible -- none of that works if the
only signal is an HTTP status code from a request that already returned.

**Why a separate `reconcile_stuck_jobs` task on top of Celery's own
retries?** Celery's `autoretry_for` only fires when an exception is raised.
A worker that's OOM-killed or loses its network connection mid-job doesn't
raise anything -- the job just sits in `processing` forever with nobody
watching it. The reconciliation task (run every 60s via Celery beat) looks
for jobs stuck in `processing` past a reasonable timeout and re-queues them.
This is the difference between "retries on failure" and "actually recovers"
-- most of the outages I'd worry about here are silent, not loud.

**Why SQLite for this repo instead of Postgres?** For a take-home this
should run with `pip install -r requirements.txt` and nothing else to stand
up. The schema (two tables, a foreign key, an index on `job_id`) is
deliberately boring SQL with no SQLite-specific features, so swapping
`DATABASE_URL` to a Postgres connection string is the entire migration.

**Why local disk storage instead of S3?** Same reasoning as SQLite --
`app/storage.py` is a two-method interface (`save`, `resolve`) specifically
so a real deployment can drop in an `S3Storage` implementation without
touching `main.py` or `tasks.py` at all.

## Running it

```bash
cp .env.example .env
pip install -r requirements.txt

# Redis is the only external dependency
docker compose up -d redis

# terminal 1: API
uvicorn app.main:app --reload

# terminal 2: worker (+ beat, for the stuck-job reconciliation schedule)
celery -A worker.celery_app worker --loglevel=info --beat
```

```bash
curl -F "file=@sample.mp3" http://localhost:8000/v1/transcriptions
# {"job_id": "...", "status": "queued"}

curl http://localhost:8000/v1/transcriptions/<job_id>
# {"status": "completed", "segments": [{"start": 0.0, "end": 2.4, "text": "..."}, ...]}
```

## Testing

```bash
pytest
```

The tests monkeypatch the ffmpeg probe, the Whisper model, and the Celery
dispatch -- they check routing, validation, and the chunk-offset stitching
logic, not the transcription engine itself. That's a deliberate line: a real
model-accuracy check belongs in a separate, slower evaluation suite, not in
the tests that run on every commit.

## Known limitations / what I'd do next with more time

- No auth on the API -- would add an API key header before this touched a
  real network.
- `faster-whisper`'s dependencies (`ctranslate2`, `av`) don't yet ship
  prebuilt wheels for every Python version on every platform the day it
  releases -- Python 3.10-3.12 is the safe range today; bleeding-edge
  versions may need a source build toolchain.
- Webhook delivery on completion isn't implemented, only polling -- worth
  adding for clients that don't want to poll.
- No word-level timestamps -- `faster-whisper` supports `word_timestamps=True`
  but I kept segment-level as the default to keep response payloads smaller;
  would expose it as an optional query parameter.
