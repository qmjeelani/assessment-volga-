"""
Exercises the chunk-and-stitch logic in transcribe_file() without touching
ffmpeg or downloading a real Whisper model -- both normalize_audio and the
model itself are faked, so this only verifies the offset math and ordering.
"""
from types import SimpleNamespace

from app import transcription
from app.audio import AudioChunk


class FakeSegment(SimpleNamespace):
    pass


class FakeModel:
    def __init__(self, segments_by_chunk):
        self._segments_by_chunk = segments_by_chunk
        self.calls = []

    def transcribe(self, path, beam_size=5):
        self.calls.append(path)
        segments = self._segments_by_chunk[path]
        info = SimpleNamespace(language="en")
        return segments, info


def test_transcribe_file_applies_chunk_offsets(monkeypatch, tmp_path):
    chunk_a = AudioChunk(path="chunk_a.wav", offset_seconds=0.0)
    chunk_b = AudioChunk(path="chunk_b.wav", offset_seconds=30.0)

    fake_model = FakeModel({
        "chunk_a.wav": [FakeSegment(start=0.0, end=2.5, text=" hello there ")],
        "chunk_b.wav": [FakeSegment(start=1.0, end=3.0, text=" second chunk ")],
    })

    monkeypatch.setattr(transcription, "normalize_audio", lambda src, dst: None)
    monkeypatch.setattr(transcription, "split_on_silence", lambda path, tmp_dir: [chunk_a, chunk_b])
    monkeypatch.setattr(transcription, "get_model", lambda: fake_model)

    result = transcription.transcribe_file("input.mp3")

    assert result["language"] == "en"
    assert result["segments"] == [
        {"start": 0.0, "end": 2.5, "text": "hello there"},
        {"start": 31.0, "end": 33.0, "text": "second chunk"},
    ]
