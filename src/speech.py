"""
src/speech.py
Speech-to-text for PrepWise AI live interviews.

Engine chain (first one that works wins):

  1. faster-whisper   — local, offline, no API key (optional: `pip install faster-whisper`)
  2. SpeechRecognition + Google Web Speech  — already installed, needs internet
  3. Nothing          — returns an empty transcript and an explanation string

The caller shows the returned note so the candidate knows why a recording could
not be transcribed (offline, no engine, silent microphone, …).
`transcribe()` never raises.
"""

from __future__ import annotations

import io
import logging
import os
import tempfile

logger = logging.getLogger(__name__)

# Whisper model used when faster-whisper is available. "base.en" balances
# accuracy and CPU speed for interview-length answers (~10-40 s).
_WHISPER_MODEL_SIZE = os.getenv("PREPWISE_WHISPER_MODEL", "base.en")
_whisper_model = None


def _via_faster_whisper(wav_bytes: bytes) -> tuple[str, str]:
    """Transcribe locally with faster-whisper (downloads the model once)."""
    global _whisper_model
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return "", "faster-whisper not installed"

    try:
        if _whisper_model is None:
            _whisper_model = WhisperModel(_WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        # faster-whisper transcribe() needs a real file path, not a file-like
        # object, so write the WAV bytes to a temp file first.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name
        try:
            segments, _info = _whisper_model.transcribe(tmp_path, vad_filter=True, beam_size=1)
            text = " ".join(seg.text.strip() for seg in segments).strip()
        finally:
            os.unlink(tmp_path)
        return text, "faster-whisper (local)"
    except Exception as exc:  # noqa: BLE001
        logger.warning("faster-whisper transcription failed: %s", exc)
        return "", f"faster-whisper failed: {exc}"


def _via_speech_recognition(wav_bytes: bytes) -> tuple[str, str]:
    """Transcribe with the Google Web Speech API (no key, needs internet)."""
    try:
        import speech_recognition as sr
    except ImportError:
        return "", "SpeechRecognition not installed"

    try:
        recognizer = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = recognizer.record(source)
        text = recognizer.recognize_google(audio, language="en-IN")
        return (text or "").strip(), "Google Web Speech"
    except sr.UnknownValueError:
        return "", "speech was not intelligible"
    except sr.RequestError as exc:
        return "", f"Google Web Speech unavailable: {exc}"
    except Exception as exc:  # noqa: BLE001
        logger.warning("speech_recognition transcription failed: %s", exc)
        return "", f"transcription failed: {exc}"


def transcribe(wav_bytes: bytes) -> tuple[str, str]:
    """Transcribe a WAV recording and return ``(text, engine_note)``.

    Tries the local engine first, then the online one. Returns ``("", reason)``
    when nothing could be transcribed — it never raises.
    """
    if not wav_bytes:
        return "", "empty recording"

    notes: list[str] = []
    for engine in (_via_faster_whisper, _via_speech_recognition):
        text, note = engine(wav_bytes)
        if text:
            return text, note
        notes.append(note)

    return "", " · ".join(n for n in notes if n)


def engine_status() -> str:
    """Short human-readable description of the available transcription engine."""
    try:
        import faster_whisper  # noqa: F401
        return f"Local Whisper ({_WHISPER_MODEL_SIZE}) — offline, no API key"
    except ImportError:
        pass
    try:
        import speech_recognition  # noqa: F401
        return "Google Web Speech (online) — no API key required"
    except ImportError:
        return "No speech engine available"
