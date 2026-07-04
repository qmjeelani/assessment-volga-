"""
Everything here exists so the rest of the pipeline never has to think about
the original file's format. Every input, regardless of container or codec,
gets normalized to 16kHz mono PCM WAV before it reaches Whisper -- that's the
format the model was trained on, and feeding it anything else just adds noise
to the transcription.
"""
import contextlib
import subprocess
import wave
from dataclasses import dataclass

import webrtcvad

SAMPLE_RATE = 16000
FRAME_MS = 30  # webrtcvad only accepts 10/20/30ms frames
MAX_CHUNK_SECONDS = 30
MIN_SILENCE_MS = 500


class UnsupportedAudioError(Exception):
    pass


def probe_has_audio_stream(path: str) -> bool:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", path],
        capture_output=True,
        text=True,
    )
    return "audio" in result.stdout


def normalize_audio(input_path: str, output_path: str) -> None:
    """Transcode any input container/codec to 16kHz mono PCM WAV."""
    if not probe_has_audio_stream(input_path):
        raise UnsupportedAudioError(f"No decodable audio stream found in {input_path}")

    result = subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", output_path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise UnsupportedAudioError(f"ffmpeg failed to normalize {input_path}: {result.stderr.strip()}")


@dataclass
class AudioChunk:
    path: str
    offset_seconds: float


def split_on_silence(normalized_wav_path: str, tmp_dir: str) -> list[AudioChunk]:
    """
    Splits a normalized WAV into chunks at silence boundaries using WebRTC VAD,
    capping each chunk at MAX_CHUNK_SECONDS. Cutting on silence instead of a
    fixed interval avoids slicing a word in half at a chunk boundary, which is
    the main source of garbled output when naively splitting long audio.
    """
    with contextlib.closing(wave.open(normalized_wav_path, "rb")) as wf:
        num_channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        frame_rate = wf.getframerate()
        pcm_data = wf.readframes(wf.getnframes())

    if frame_rate != SAMPLE_RATE or num_channels != 1 or sample_width != 2:
        raise UnsupportedAudioError("Expected 16kHz mono 16-bit PCM WAV going into VAD")

    vad = webrtcvad.Vad(2)  # aggressiveness 0-3; 2 balances false splits vs missed silence
    bytes_per_frame = int(SAMPLE_RATE * (FRAME_MS / 1000.0) * sample_width)
    frames = [pcm_data[i:i + bytes_per_frame] for i in range(0, len(pcm_data), bytes_per_frame)]

    chunks: list[AudioChunk] = []
    current_frames: list[bytes] = []
    current_start_frame = 0
    silence_run_ms = 0

    def flush():
        if not current_frames:
            return
        chunk_path = f"{tmp_dir}/chunk_{len(chunks)}.wav"
        with contextlib.closing(wave.open(chunk_path, "wb")) as out:
            out.setnchannels(1)
            out.setsampwidth(sample_width)
            out.setframerate(SAMPLE_RATE)
            out.writeframes(b"".join(current_frames))
        offset = current_start_frame * (FRAME_MS / 1000.0)
        chunks.append(AudioChunk(path=chunk_path, offset_seconds=offset))

    for idx, frame in enumerate(frames):
        if len(frame) < bytes_per_frame:
            break  # trailing partial frame, drop rather than feed VAD a malformed one

        is_speech = vad.is_speech(frame, SAMPLE_RATE)
        current_frames.append(frame)

        chunk_duration_ms = len(current_frames) * FRAME_MS
        if not is_speech:
            silence_run_ms += FRAME_MS
        else:
            silence_run_ms = 0

        hit_silence_boundary = silence_run_ms >= MIN_SILENCE_MS
        hit_max_length = chunk_duration_ms >= MAX_CHUNK_SECONDS * 1000

        if hit_silence_boundary or hit_max_length:
            flush()
            current_start_frame = idx + 1
            current_frames = []
            silence_run_ms = 0

    flush(current_start_frame)
    return chunks or [AudioChunk(path=normalized_wav_path, offset_seconds=0.0)]
