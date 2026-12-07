"""
src/governance.py
-----------------
Audit logging and governance utilities for PrepWise AI.

Every LLM interaction is recorded as a JSON line in
``logs/governance_audit.jsonl`` and also written to the SQLite audit_logs
table via ``src.database.log_audit_event``.

This module deliberately does NOT import from guardrails.py to avoid any
circular dependency.
"""

import hashlib
import json
import os
from datetime import datetime

from src.database import log_audit_event as _db_log_audit_event

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_FILE: str = os.path.join(_PROJECT_ROOT, "logs", "governance_audit.jsonl")

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ensure_log_dir() -> None:
    """Create the ``logs/`` directory if it does not already exist."""
    log_dir = os.path.dirname(LOG_FILE)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)


def _hash(text: str) -> str:
    """Return the first 16 hex characters of the SHA-256 hash of *text*."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def log_event(
    event_type: str,
    user_id: int,
    input_text: str,
    output_text: str,
    flagged: bool = False,
    metadata: dict | None = None,
) -> None:
    """
    Record a governance audit event.

    Computes SHA-256 hashes of *input_text* and *output_text*, then:
    1. Appends a JSON line to ``logs/governance_audit.jsonl``.
    2. Calls ``database.log_audit_event()`` to persist to SQLite.

    File I/O exceptions are caught and printed; they never bubble up so a
    logging failure cannot crash a user-facing flow.

    Parameters
    ----------
    event_type : str
        A short label such as ``"question_generation"`` or ``"evaluation"``.
    user_id : int
        The ID of the authenticated user (use 0 for anonymous / system calls).
    input_text : str
        The raw (pre-masked) or masked input sent to the LLM.
    output_text : str
        The LLM response text.
    flagged : bool
        ``True`` if guardrails detected a problem with this interaction.
    metadata : dict | None
        Optional extra fields (e.g. role, difficulty, grounded flag).
    """
    input_hash = _hash(input_text)
    output_hash = _hash(output_text)
    timestamp = datetime.utcnow().isoformat()

    record: dict = {
        "timestamp": timestamp,
        "event_type": event_type,
        "user_id": user_id,
        "input_hash": input_hash,
        "output_hash": output_hash,
        "flagged": flagged,
        "metadata": metadata or {},
    }

    # --- Write to JSONL file ---
    try:
        _ensure_log_dir()
        with open(LOG_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except OSError as exc:
        print(f"[governance] WARNING: could not write to {LOG_FILE}: {exc}")

    # --- Write to SQLite audit_logs table ---
    try:
        combined_hash = f"{input_hash}:{output_hash}"
        _db_log_audit_event(
            event_type=event_type,
            user_id=user_id,
            payload_hash=combined_hash,
            flagged=flagged,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[governance] WARNING: database audit log failed: {exc}")


def get_audit_summary() -> dict:
    """
    Read ``logs/governance_audit.jsonl`` and return a summary dict.

    Returns
    -------
    dict with keys:
        ``total_events`` – int
        ``flagged_count`` – int
        ``event_type_counts`` – dict[str, int]
        ``recent_events`` – list[dict] (last 10 events, newest last)

    Returns a zero-count summary dict if the log file is missing or empty.
    """
    empty: dict = {
        "total_events": 0,
        "flagged_count": 0,
        "event_type_counts": {},
        "recent_events": [],
    }

    if not os.path.exists(LOG_FILE):
        return empty

    events: list[dict] = []
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue  # skip malformed lines
    except OSError:
        return empty

    if not events:
        return empty

    flagged_count = sum(1 for e in events if e.get("flagged"))

    event_type_counts: dict[str, int] = {}
    for e in events:
        et = e.get("event_type", "unknown")
        event_type_counts[et] = event_type_counts.get(et, 0) + 1

    return {
        "total_events": len(events),
        "flagged_count": flagged_count,
        "event_type_counts": event_type_counts,
        "recent_events": events[-10:],
    }


# ---------------------------------------------------------------------------
# Responsible AI Statement
# ---------------------------------------------------------------------------

RESPONSIBLE_AI_STATEMENT: str = (
    "PrepWise AI is built in alignment with IBM's Responsible AI principles. "
    "Transparency: users are informed when AI is generating content and what "
    "data is being processed. "
    "Fairness: evaluation rubrics are grounded in role-specific skills and "
    "competencies, not personal attributes, to minimise demographic bias. "
    "Privacy & Security: personally identifiable information is masked before "
    "any text reaches the IBM watsonx.ai model, and all interactions are "
    "hashed and logged for auditability without storing raw personal data. "
    "Human Oversight: all AI-generated scores and recommendations are "
    "presented as directional guidance; final decisions remain with the user "
    "and qualified professionals. "
    "Robustness: prompt injection and jailbreak attempts are detected and "
    "blocked before reaching the LLM, and every output is validated for "
    "minimum length and contextual grounding."
)
