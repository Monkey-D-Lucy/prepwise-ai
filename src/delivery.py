"""
src/delivery.py
Speaking-delivery metrics for PrepWise AI — computed locally, no extra deps.

Given a transcript and (optionally) the recorded WAV bytes, this module derives
the things interview coaches actually judge beyond content:

  * pace            — words per minute (WPM) and a slow/good/brisk/fast band
  * filler words    — "um", "like", "basically", "you know", ...
  * hedges          — "I think", "maybe", "not sure", ...
  * pauses          — silences longer than 0.7 s, longest pause, silence ratio

Audio analysis uses only the standard library (`wave` + `audioop`, 16-bit PCM),
so nothing has to be installed and nothing leaves the machine.
"""

from __future__ import annotations

import io
import logging
import re
import wave

logger = logging.getLogger(__name__)

# Terms counted as filler. Multi-word entries are matched with word boundaries.
_FILLERS = (
    "um", "uh", "erm", "hmm", "like", "you know", "basically", "actually",
    "literally", "i mean", "sort of", "kind of", "obviously", "right",
)

# Hedging phrases that weaken an answer's authority.
_HEDGES = (
    "i think", "i guess", "i believe", "maybe", "probably", "not sure",
    "i'm not sure", "hopefully", "sort of", "kind of", "or something",
)

def wav_duration(wav_bytes: bytes) -> float:
    """Return the duration of a WAV blob in seconds (0.0 if unreadable)."""
    if not wav_bytes:
        return 0.0
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
        return round(frames / float(rate), 2) if rate else 0.0
    except Exception as exc:  # noqa: BLE001
        logger.debug("wav_duration failed: %s", exc)
        return 0.0


def _pause_stats(
    wav_bytes: bytes,
    silence_ratio_of_peak: float = 0.06,
    min_pause_s: float = 0.7,
    frame_ms: int = 30,
) -> dict:
    """Detect pauses in a 16-bit PCM WAV using per-frame RMS energy."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            width = wf.getsampwidth()
            rate = wf.getframerate()
            channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
    except Exception as exc:  # noqa: BLE001
        logger.debug("pause analysis skipped: %s", exc)
        return {}

    if width != 2 or not raw or not rate:
        return {}

    try:
        import audioop  # stdlib on Python <= 3.12
    except ImportError:  # pragma: no cover - Python 3.13+
        return {}

    frame_bytes = max(1, int(rate * frame_ms / 1000)) * width * channels
    levels: list[int] = []
    for start in range(0, len(raw) - frame_bytes + 1, frame_bytes):
        try:
            levels.append(audioop.rms(raw[start:start + frame_bytes], width))
        except Exception:  # noqa: BLE001
            break
    if not levels:
        return {}

    peak = max(levels)
    if peak <= 0:
        return {}

    threshold = peak * silence_ratio_of_peak
    silent_runs: list[int] = []
    run = 0
    for level in levels:
        if level < threshold:
            run += 1
        elif run:
            silent_runs.append(run)
            run = 0
    if run:
        silent_runs.append(run)

    frame_s = frame_ms / 1000
    long_pauses = [r * frame_s for r in silent_runs if r * frame_s >= min_pause_s]

    return {
        "pause_count": len(long_pauses),
        "longest_pause_s": round(max(long_pauses), 1) if long_pauses else 0.0,
    }


def _count_terms(text: str, terms: tuple[str, ...]) -> dict[str, int]:
    """Count whole-word occurrences of each term in *text*."""
    lowered = text.lower()
    found: dict[str, int] = {}
    for term in terms:
        hits = len(re.findall(rf"(?<!\w){re.escape(term)}(?!\w)", lowered))
        if hits:
            found[term] = hits
    return found


def analyze(transcript: str, audio_bytes: bytes | None = None) -> dict:
    """Build a delivery profile from a transcript plus the recording it came from.

    Parameters
    ----------
    transcript  : The (already transcribed) spoken answer.
    audio_bytes : Optional WAV blob — enables pace and pause measurements.

    Returns
    -------
    Dict with duration_s, wpm, filler_total, pause_count, band, tips.
    """
    text = (transcript or "").strip()
    word_count = len(re.findall(r"[A-Za-z']+", text))

    duration_s = wav_duration(audio_bytes) if audio_bytes else 0.0
    wpm = int(round(word_count / (duration_s / 60))) if duration_s > 0 and word_count else 0

    fillers = _count_terms(text, _FILLERS)
    filler_total = sum(fillers.values())
    filler_rate = round(filler_total / word_count * 100, 1) if word_count else 0.0
    hedge_total = sum(_count_terms(text, _HEDGES).values())

    pause_info = _pause_stats(audio_bytes) if audio_bytes else {}
    pause_count = int(pause_info.get("pause_count", 0))
    longest_pause = float(pause_info.get("longest_pause_s", 0.0))

    if not word_count:
        band = "No speech detected"
    elif filler_rate > 6:
        band = "Filler-heavy"
    elif wpm and wpm < 100:
        band = "Hesitant"
    elif wpm > 190:
        band = "Rushed"
    elif hedge_total >= 3:
        band = "Tentative"
    else:
        band = "Confident"

    tips: list[str] = []
    if wpm and wpm < 100:
        tips.append(f"You spoke at {wpm} wpm — aim for 120–150 wpm so the interviewer can follow your reasoning.")
    elif wpm > 190:
        tips.append(f"You spoke at {wpm} wpm — slow down to ~140 wpm and land your key points.")
    if filler_total:
        worst = ", ".join(f"“{t}” ×{c}" for t, c in sorted(fillers.items(), key=lambda kv: -kv[1])[:3])
        tips.append(f"Cut filler words ({worst}). A half-second pause reads better than “um”.")
    if hedge_total >= 3:
        tips.append("Too many hedges (“I think”, “maybe”) — state your answer, then name the uncertainty once.")
    if longest_pause >= 2.0:
        tips.append(f"Your longest silence was {longest_pause:.1f}s — narrate your thinking out loud instead of going quiet.")
    if word_count and word_count < 40:
        tips.append("Very short answer — add a concrete example or the trade-off you considered.")
    if not tips:
        tips.append("Delivery looked solid: steady pace, few fillers, no long gaps.")

    return {
        "duration_s": round(float(duration_s), 1),
        "wpm": wpm,
        "filler_total": filler_total,
        "pause_count": pause_count,
        "band": band,
        "tips": tips,
    }


def summarize(profiles: list[dict | None]) -> dict | None:
    """Aggregate per-answer profiles into one session-level summary.

    Returns None when no answer was spoken, so callers can store nothing rather
    than a row of zeroes.
    """
    spoken = [p for p in profiles if p and p.get("wpm")]
    if not spoken:
        return None

    fillers = sum(p.get("filler_total", 0) for p in spoken)
    pauses = sum(p.get("pause_count", 0) for p in spoken)
    return {
        "spoken_answers": len(spoken),
        "avg_wpm": int(round(sum(p["wpm"] for p in spoken) / len(spoken))),
        "filler_total": fillers,
        "pause_total": pauses,
        "avg_filler_per_answer": round(fillers / len(spoken), 1),
    }
