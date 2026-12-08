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
import wave

import numpy as np

logger = logging.getLogger(__name__)

# Whisper model used when faster-whisper is available. "base.en" balances
# accuracy and CPU speed for interview-length answers (~10-40 s).
_WHISPER_MODEL_SIZE = os.getenv("PREPWISE_WHISPER_MODEL", "base.en")
_whisper_model = None


def _wav_bytes_to_array(wav_bytes: bytes) -> tuple[np.ndarray | None, str | None]:
    """Decode WAV bytes into a mono float32 numpy array for faster-whisper.

    Returns ``(array, None)`` on success or ``(None, reason)`` on failure.
    Uses only the standard library ``wave`` module so no external ``open()``
    call on a file path is involved (some faster-whisper builds choke on
    ``open()`` kwargs when given a file path).
    """
    try:
        with io.BytesIO(wav_bytes) as buf:
            with wave.open(buf, "rb") as wf:
                n_channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                n_frames = wf.getnframes()
                raw = wf.readframes(n_frames)
    except wave.Error as exc:
        return None, f"cannot decode WAV: {exc}"

    if sample_width == 1:
        dtype = np.uint8
    elif sample_width == 2:
        dtype = np.int16
    elif sample_width == 4:
        dtype = np.int32
    else:
        return None, f"unsupported sample width {sample_width}"

    audio = np.frombuffer(raw, dtype=dtype)
    if n_channels > 1 and audio.size > 1:
        audio = audio.reshape(-1, n_channels)[:, 0]

    # Normalize to float32 in [-1, 1], which is what faster-whisper expects.
    if dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128.0) / 128.0
    else:
        audio = audio.astype(np.float32) / float(np.iinfo(dtype).max)

    return audio, None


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

        audio, err = _wav_bytes_to_array(wav_bytes)
        if err:
            return "", err

        # Pass a numpy array, not a file path, so faster-whisper never opens
        # a file on disk for the audio input.
        segments, _info = _whisper_model.transcribe(audio, vad_filter=True, beam_size=1)
        text = " ".join(seg.text.strip() for seg in segments).strip()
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
