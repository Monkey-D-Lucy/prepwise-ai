"""
src/progress_tracker.py
========================
Adaptive difficulty progression and topic coverage tracking for PrepWise AI.

Analyses session history to:
  - Recommend the next session's difficulty level (Easy / Medium / Hard)
  - Identify which question types / topics have been practised vs neglected
  - Detect improvement streaks and plateaus
  - Surface focus recommendations for the next session

This module is pure Python — no LLM calls, no network, no Streamlit imports.
It reads from the database layer only.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from statistics import mean, stdev
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Minimum number of sessions before making adaptive recommendations
_MIN_SESSIONS_FOR_ADAPTATION = 2

# Score thresholds for difficulty progression
_PROMOTION_THRESHOLD  = 7.5   # avg score above this → promote difficulty
_DEMOTION_THRESHOLD   = 4.5   # avg score below this → demote difficulty
_PLATEAU_STDEV_MAX    = 0.5   # stdev below this across last 3 sessions → plateau

_DIFFICULTY_LADDER = ["Easy", "Medium", "Hard"]

# Question types tracked for coverage
_ALL_Q_TYPES = ["technical", "behavioral", "situational", "role_specific"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recommend_next_difficulty(sessions: list[dict]) -> str:
    """
    Recommend the next session difficulty based on recent performance.

    Parameters
    ----------
    sessions : List of session dicts from database.get_sessions_for_user().
               Each must have keys: overall_score, difficulty.

    Returns
    -------
    Difficulty string: "Easy", "Medium", or "Hard".
    """
    if not sessions or len(sessions) < _MIN_SESSIONS_FOR_ADAPTATION:
        return "Medium"  # default starting point

    # Use last 3 sessions for the recommendation window
    recent = sessions[-3:]
    recent_scores = [float(s.get("overall_score", 0.0)) for s in recent]
    avg = mean(recent_scores)

    # Current difficulty from the most recent session
    current_diff = sessions[-1].get("difficulty", "Medium")
    if current_diff not in _DIFFICULTY_LADDER:
        current_diff = "Medium"
    current_idx = _DIFFICULTY_LADDER.index(current_diff)

    if avg >= _PROMOTION_THRESHOLD and current_idx < len(_DIFFICULTY_LADDER) - 1:
        recommended = _DIFFICULTY_LADDER[current_idx + 1]
        logger.info("Difficulty promotion: %s → %s (avg=%.2f)", current_diff, recommended, avg)
        return recommended

    if avg < _DEMOTION_THRESHOLD and current_idx > 0:
        recommended = _DIFFICULTY_LADDER[current_idx - 1]
        logger.info("Difficulty demotion: %s → %s (avg=%.2f)", current_diff, recommended, avg)
        return recommended

    return current_diff


def get_topic_coverage(sessions: list[dict]) -> dict[str, dict]:
    """
    Analyse which question types have been practised and how well.

    Parameters
    ----------
    sessions : List of session dicts. Each must have scores_json
               (a JSON list of evaluation dicts with question_type and score).

    Returns
    -------
    Dict mapping question_type → {
        "sessions_seen": int,
        "avg_score":     float,
        "trend":         str ("Improving" | "Declining" | "Stable" | "Not practised"),
        "recommendation": str,
    }
    """
    import json

    type_scores: dict[str, list[float]] = defaultdict(list)

    for session in sessions:
        raw = session.get("scores_json") or "[]"
        try:
            evals = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            continue
        for ev in evals:
            q_type = ev.get("question_type") or ev.get("type", "unknown")
            try:
                score = float(ev.get("score", 0.0))
                type_scores[q_type].append(score)
            except (TypeError, ValueError):
                pass

    coverage: dict[str, dict] = {}
    for q_type in _ALL_Q_TYPES:
        scores = type_scores.get(q_type, [])
        if not scores:
            coverage[q_type] = {
                "sessions_seen": 0,
                "avg_score": 0.0,
                "trend": "Not practised",
                "recommendation": f"Include {q_type.replace('_', ' ')} questions in your next session.",
            }
            continue

        avg = round(mean(scores), 2)

        # Trend: compare first half vs second half of scores
        mid = len(scores) // 2
        if mid >= 1:
            first_half_avg = mean(scores[:mid])
            second_half_avg = mean(scores[mid:])
            diff = second_half_avg - first_half_avg
            trend = "Improving" if diff > 0.5 else ("Declining" if diff < -0.5 else "Stable")
        else:
            trend = "Stable"

        rec = _build_type_recommendation(q_type, avg, trend)

        coverage[q_type] = {
            "sessions_seen": len(scores),
            "avg_score": avg,
            "trend": trend,
            "recommendation": rec,
        }

    return coverage


def detect_plateau(sessions: list[dict], window: int = 3) -> bool:
    """
    Return True if the candidate's overall scores have plateaued in the last
    *window* sessions (low variance, neither improving nor declining).

    Parameters
    ----------
    sessions : List of session dicts with overall_score.
    window   : Number of recent sessions to examine.
    """
    if len(sessions) < window:
        return False

    recent_scores = [float(s.get("overall_score", 0.0)) for s in sessions[-window:]]
    if len(set(recent_scores)) == 1:
        return True  # all identical

    try:
        return stdev(recent_scores) < _PLATEAU_STDEV_MAX
    except Exception:
        return False


def get_focus_recommendations(sessions: list[dict]) -> list[str]:
    """
    Return an ordered list of plain-text focus recommendations for the next session.

    Combines difficulty progression, topic coverage, and plateau detection.

    Parameters
    ----------
    sessions : List of session dicts from the database.

    Returns
    -------
    List of recommendation strings (3–6 items), highest priority first.
    """
    if not sessions:
        return [
            "Complete your first mock interview session to unlock personalised recommendations.",
            "Start with Medium difficulty to establish your baseline.",
            "Make sure your profile and target role are set up for tailored questions.",
        ]

    recs: list[str] = []

    # 1 — Difficulty recommendation
    next_diff = recommend_next_difficulty(sessions)
    current_diff = sessions[-1].get("difficulty", "Medium")
    if next_diff != current_diff:
        direction = "step up to" if _DIFFICULTY_LADDER.index(next_diff) > _DIFFICULTY_LADDER.index(current_diff) else "step back to"
        recs.append(f"Your recent performance suggests you're ready to {direction} **{next_diff}** difficulty.")
    else:
        recs.append(f"Continue at **{current_diff}** difficulty — you're making consistent progress.")

    # 2 — Plateau detection
    if detect_plateau(sessions):
        recs.append(
            "Your scores have plateaued. Try switching question types or reviewing "
            "model answers to break through."
        )

    # 3 — Topic coverage gaps
    coverage = get_topic_coverage(sessions)
    not_practised = [t for t, v in coverage.items() if v["trend"] == "Not practised"]
    declining = [t for t, v in coverage.items() if v["trend"] == "Declining"]

    if not_practised:
        types_str = " and ".join(t.replace("_", " ") for t in not_practised[:2])
        recs.append(f"You haven't practised **{types_str}** questions yet — add them to your next session.")

    if declining:
        types_str = ", ".join(t.replace("_", " ") for t in declining[:2])
        recs.append(f"Your **{types_str}** scores are declining — focus on these areas next.")

    # 4 — Low-scoring type
    scored = {t: v["avg_score"] for t, v in coverage.items() if v["sessions_seen"] > 0}
    if scored:
        worst_type = min(scored, key=scored.get)
        worst_avg  = scored[worst_type]
        if worst_avg < 6.0:
            recs.append(
                f"Your weakest area is **{worst_type.replace('_', ' ')}** (avg {worst_avg:.1f}/10). "
                "Review the model answers and delivery tips from your last session."
            )

    # 5 — Positive reinforcement if doing well
    recent_avg = mean(float(s.get("overall_score", 0.0)) for s in sessions[-3:]) if len(sessions) >= 3 else 0.0
    if recent_avg >= 7.5:
        recs.append(
            f"Excellent recent average ({recent_avg:.1f}/10)! "
            "Consider practising a Hard-difficulty session or targeting a specific company's interview style."
        )

    return recs[:6]  # cap at 6 recommendations


def get_session_summary_stats(sessions: list[dict]) -> dict:
    """
    Compute high-level statistics across all sessions for the performance dashboard.

    Returns
    -------
    {
        total_sessions       : int,
        avg_score            : float,
        best_score           : float,
        worst_score          : float,
        best_role            : str,
        most_practised_role  : str,
        improvement_pct      : float  — % change from first to last session,
        current_streak       : int    — consecutive sessions above 7.0,
        recommended_difficulty: str,
    }
    """
    if not sessions:
        return {
            "total_sessions": 0,
            "avg_score": 0.0,
            "best_score": 0.0,
            "worst_score": 0.0,
            "best_role": "—",
            "most_practised_role": "—",
            "improvement_pct": 0.0,
            "current_streak": 0,
            "recommended_difficulty": "Medium",
        }

    scores = [float(s.get("overall_score", 0.0)) for s in sessions]
    avg    = round(mean(scores), 2)
    best   = round(max(scores), 2)
    worst  = round(min(scores), 2)

    # Best role by average score
    role_scores: dict[str, list[float]] = defaultdict(list)
    for s in sessions:
        role = s.get("role", "Unknown")
        role_scores[role].append(float(s.get("overall_score", 0.0)))
    best_role = max(role_scores, key=lambda r: mean(role_scores[r])) if role_scores else "—"
    most_practised = max(role_scores, key=lambda r: len(role_scores[r])) if role_scores else "—"

    # Improvement: compare first session score to last
    improvement_pct = 0.0
    if len(scores) >= 2 and scores[0] > 0:
        improvement_pct = round(((scores[-1] - scores[0]) / scores[0]) * 100, 1)

    # Streak: consecutive sessions at end with score >= 7.0
    streak = 0
    for s in reversed(sessions):
        if float(s.get("overall_score", 0.0)) >= 7.0:
            streak += 1
        else:
            break

    return {
        "total_sessions": len(sessions),
        "avg_score": avg,
        "best_score": best,
        "worst_score": worst,
        "best_role": best_role,
        "most_practised_role": most_practised,
        "improvement_pct": improvement_pct,
        "current_streak": streak,
        "recommended_difficulty": recommend_next_difficulty(sessions),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_type_recommendation(q_type: str, avg: float, trend: str) -> str:
    """Build a human-readable recommendation string for a question type."""
    label = q_type.replace("_", " ").title()

    if avg >= 8.0:
        return f"Excellent {label} performance (avg {avg:.1f}/10). Maintain with one session per week."
    if avg >= 6.0 and trend == "Improving":
        return f"Good {label} progress (avg {avg:.1f}/10 and improving). Keep up the momentum."
    if avg >= 6.0:
        return f"Solid {label} score (avg {avg:.1f}/10). Focus on edge cases and depth."
    if avg >= 4.0:
        return (
            f"{label} needs work (avg {avg:.1f}/10). "
            "Review model answers, study core concepts, and practise with STAR format for behavioral questions."
        )
    return (
        f"{label} is a critical gap (avg {avg:.1f}/10). "
        "Prioritise this area — dedicate at least two sessions per week."
    )
