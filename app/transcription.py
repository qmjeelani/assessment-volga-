import tempfile

from faster_whisper import WhisperModel

from app.audio import normalize_audio, split_on_silence
from app.config import settings

_model: WhisperModel | None = None


def get_model() -> WhisperModel:
    """Lazy-loaded singleton -- avoids loading the model at import time, which
    would slow down anything that imports this module (tests, CLI tools, etc.)
    without ever needing to transcribe."""
    global _model
    if _model is None:
        _model = WhisperModel(
            settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
    return _model


def transcribe_file(input_path: str) -> dict:
    """
    Transcribes a single audio file end to end: normalize -> VAD-chunk ->
    transcribe each chunk -> stitch segments back into one timeline using
    absolute (not chunk-relative) timestamps.

    Chunking even "short" files through the same code path as long ones
    keeps this function's behavior consistent regardless of input length --
    there's no separate short-file branch to fall out of sync with the
    long-file one.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        normalized_path = f"{tmp_dir}/normalized.wav"
        normalize_audio(input_path, normalized_path)

        chunks = split_on_silence(normalized_path, tmp_dir)
        model = get_model()

        all_segments = []
        detected_language = None

        for chunk in chunks:
            segments, info = model.transcribe(chunk.path, beam_size=5)
            if detected_language is None:
                detected_language = info.language

            for seg in segments:
                all_segments.append({
                    "start": round(seg.start + chunk.offset_seconds, 2),
                    "end": round(seg.end + chunk.offset_seconds, 2),
                    "text": seg.text.strip(),
                })

        all_segments.sort(key=lambda s: s["start"])
        return {"language": detected_language, "segments": all_segments}
