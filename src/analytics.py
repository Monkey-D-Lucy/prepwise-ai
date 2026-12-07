"""
src/analytics.py
----------------
Analytics helpers for the PrepWise AI performance dashboard.
Computes KPI metrics and builds Plotly figures with the IBM Blue palette.
"""

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.database import get_sessions_for_user

# ---------------------------------------------------------------------------
# Shared style constants
# ---------------------------------------------------------------------------

_IBM_BLUE = "#0F62FE"
_GRID_COLOR = "#334155"
_FONT_COLOR = "#F8FAFC"
_TRANSPARENT = "rgba(0,0,0,0)"

_LAYOUT_BASE = dict(
    plot_bgcolor=_TRANSPARENT,
    paper_bgcolor=_TRANSPARENT,
    font=dict(color=_FONT_COLOR, family="-apple-system, 'Segoe UI', system-ui, sans-serif"),
    margin=dict(l=40, r=20, t=50, b=40),
)

# Internal question type keys (lowercase, underscore) used throughout the codebase
_INTERNAL_TYPES = ["technical", "behavioral", "situational", "role_specific"]

# Display names for UI
_DISPLAY_NAMES = {
    "technical": "Technical",
    "behavioral": "Behavioral",
    "situational": "Situational",
    "role_specific": "Role Specific",
}

# For backwards compatibility
_QUESTION_TYPES = ["Technical", "Behavioral", "Situational", "Role Specific"]


# ---------------------------------------------------------------------------
# 1. Performance summary
# ---------------------------------------------------------------------------

def get_performance_summary(user_id: int) -> dict:
    """
    Return KPI metrics for *user_id*.

    Returns:
        {
            "total_sessions": int,
            "avg_score": float,
            "best_role": str,
            "improvement_trend": str  # "Improving" | "Declining" | "Stable" | "No data"
        }
    """
    sessions = get_sessions_for_user(user_id)

    if not sessions:
        return {
            "total_sessions": 0,
            "avg_score": 0.0,
            "best_role": "",
            "improvement_trend": "No data",
        }

    total_sessions = len(sessions)

    # Average overall score (skip None values)
    scores = [s["overall_score"] for s in sessions if s.get("overall_score") is not None]
    avg_score = round(float(np.mean(scores)), 2) if scores else 0.0

    # Best role: role with highest mean overall_score
    role_scores: dict[str, list] = {}
    for s in sessions:
        role = s.get("role") or "Unknown"
        sc = s.get("overall_score")
        if sc is not None:
            role_scores.setdefault(role, []).append(sc)
    best_role = (
        max(role_scores, key=lambda r: np.mean(role_scores[r]))
        if role_scores
        else ""
    )

    # Improvement trend: slope of the last 5 overall_scores (oldest→newest order)
    # get_sessions_for_user returns newest-first, so reverse for chronological order
    recent_scores = [
        s["overall_score"]
        for s in reversed(sessions[:5])
        if s.get("overall_score") is not None
    ]
    if len(recent_scores) >= 2:
        x = np.arange(len(recent_scores), dtype=float)
        slope = float(np.polyfit(x, recent_scores, 1)[0])
        if slope > 0.1:
            trend = "Improving"
        elif slope < -0.1:
            trend = "Declining"
        else:
            trend = "Stable"
    else:
        trend = "Stable"

    return {
        "total_sessions": total_sessions,
        "avg_score": avg_score,
        "best_role": best_role,
        "improvement_trend": trend,
    }


# ---------------------------------------------------------------------------
# 2. Score history line chart
# ---------------------------------------------------------------------------

def _short_date(created: str) -> str:
    """ISO timestamp -> "MMM DD" for chart axes (falls back to the raw date)."""
    try:
        from datetime import datetime as _dt

        return _dt.fromisoformat(str(created).replace("Z", "+00:00")).strftime("%b %d")
    except Exception:  # noqa: BLE001
        return str(created)[:10]


def session_delivery(session: dict) -> dict:
    """Return the stored delivery summary for a session row ({} when absent)."""
    raw = session.get("delivery_json")
    if not raw:
        return {}
    try:
        return json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def plot_score_history(sessions: list) -> go.Figure:
    """
    Line + marker chart of overall_score over time.

    Args:
        sessions: list of session dicts (newest-first from DB).
    Returns:
        go.Figure
    """
    fig = go.Figure()

    if not sessions:
        fig.add_annotation(
            text="No session data yet",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(color=_FONT_COLOR, size=14),
        )
    else:
        # Chronological order for the chart
        ordered = list(reversed(sessions))
        dates = [_short_date(s.get("created_at", "")) for s in ordered]

        y_vals = [s.get("overall_score") or 0 for s in ordered]

        fig.add_trace(
            go.Scatter(
                x=dates,
                y=y_vals,
                mode="lines+markers",
                line=dict(color=_IBM_BLUE, width=2),
                marker=dict(color=_IBM_BLUE, size=8),
                name="Overall Score",
            )
        )

    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Score History", font=dict(color=_FONT_COLOR, size=16)),
        xaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR),
        yaxis=dict(range=[0, 10], gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR),
    )
    return fig


# ---------------------------------------------------------------------------
# 3. Speaking-pace history
# ---------------------------------------------------------------------------

def plot_pace_history(sessions: list) -> go.Figure:
    """Line chart of average speaking pace per session, with the target band.

    Sessions without stored delivery data (written interviews) are skipped.
    """
    points = []
    for s in reversed(sessions):  # chronological
        summary = session_delivery(s)
        if summary.get("avg_wpm"):
            points.append((s.get("created_at", ""), summary))

    fig = go.Figure()

    if not points:
        fig.add_annotation(
            text="No spoken answers recorded yet",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(color=_FONT_COLOR, size=14),
        )
    else:
        dates = [_short_date(created) for created, _ in points]
        hover = [
            f"{d.get('spoken_answers', 0)} spoken answer(s)<br>"
            f"{d.get('filler_total', 0)} fillers · {d.get('pause_total', 0)} long pauses"
            for _, d in points
        ]
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=[d["avg_wpm"] for _, d in points],
                mode="lines+markers",
                line=dict(color="#38BDF8", width=2),
                marker=dict(color="#38BDF8", size=8),
                customdata=hover,
                hovertemplate="%{x}<br><b>%{y} wpm</b><br>%{customdata}<extra></extra>",
                name="Average pace",
            )
        )
        # 120–160 wpm is the comfortable interview range
        fig.add_hrect(
            y0=120, y1=160,
            fillcolor="rgba(34,197,94,0.10)",
            line_width=0,
            annotation_text="target 120–160 wpm",
            annotation_position="top left",
            annotation_font=dict(color="#86EFAC", size=11),
        )

    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Speaking Pace Over Time", font=dict(color=_FONT_COLOR, size=16)),
        xaxis=dict(gridcolor=_GRID_COLOR, zerolinecolor=_GRID_COLOR),
        yaxis=dict(
            title="words / minute",
            range=[60, 220],
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Category radar chart
# ---------------------------------------------------------------------------

def _normalize_category_keys(scores_dict: dict) -> dict:
    """Map various category key formats to internal keys."""
    if not scores_dict:
        return {}
    normalized = {}
    for k, v in scores_dict.items():
        key_lower = str(k).lower().replace(" ", "_").replace("-", "_")
        # Map common variations
        if key_lower in ("technical", "tech"):
            norm_key = "technical"
        elif key_lower in ("behavioral", "behavioural", "behavior"):
            norm_key = "behavioral"
        elif key_lower in ("situational", "situation"):
            norm_key = "situational"
        elif key_lower in ("role_specific", "role specific", "role-specific", "rolespecific", "role"):
            norm_key = "role_specific"
        else:
            norm_key = key_lower
        normalized[norm_key] = float(v)
    return normalized


def plot_category_radar(scores_dict: dict) -> go.Figure:
    """
    Radar / spider chart of scores per question category.

    Args:
        scores_dict: {category_name: score_0_to_10, …}
           Keys can be internal (e.g., "technical") or display (e.g., "Technical").
    Returns:
        go.Figure
    """
    normalized = _normalize_category_keys(scores_dict)
    categories = _INTERNAL_TYPES

    if not normalized:
        values = [5, 5, 5, 5]
    else:
        values = [float(normalized.get(c, 0)) for c in categories]

    # Close the polygon
    r_vals = values + [values[0]]
    # Use display names for the radar chart labels
    theta_vals = [_DISPLAY_NAMES[c] for c in categories] + [_DISPLAY_NAMES[categories[0]]]

    fig = go.Figure(
        go.Scatterpolar(
            r=r_vals,
            theta=theta_vals,
            fill="toself",
            fillcolor="rgba(15, 98, 254, 0.3)",
            line=dict(color=_IBM_BLUE, width=2),
            name="Category Score",
        )
    )

    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Category Performance", font=dict(color=_FONT_COLOR, size=16)),
        polar=dict(
            bgcolor=_TRANSPARENT,
            gridshape="linear",
            angularaxis=dict(gridcolor=_GRID_COLOR, linecolor=_GRID_COLOR),
            radialaxis=dict(
                range=[0, 10],
                gridcolor=_GRID_COLOR,
                linecolor=_GRID_COLOR,
                tickfont=dict(color=_FONT_COLOR),
            ),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# 4. Roadmap progress horizontal bar chart
# ---------------------------------------------------------------------------

_PRIORITY_COLORS = {
    "High": "#EF4444",
    "Medium": "#F59E0B",
    "Low": "#22C55E",
}


def plot_roadmap_progress(tasks: list) -> go.Figure:
    """
    Horizontal bar chart showing completion percentage per roadmap task.

    Args:
        tasks: list of roadmap task dicts with keys task_title, status, priority.
    Returns:
        go.Figure
    """
    fig = go.Figure()

    if not tasks:
        fig.add_annotation(
            text="No roadmap tasks yet",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(color=_FONT_COLOR, size=14),
        )
    else:
        for task in tasks:
            title = (task.get("task_title") or "Untitled")[:30]
            completion = 100 if task.get("status") == "completed" else 0
            priority = task.get("priority", "Medium")
            color = _PRIORITY_COLORS.get(priority, _IBM_BLUE)

            fig.add_trace(
                go.Bar(
                    x=[completion],
                    y=[title],
                    orientation="h",
                    marker_color=color,
                    name=priority,
                    showlegend=False,
                )
            )

    fig.update_layout(
        **_LAYOUT_BASE,
        title=dict(text="Learning Roadmap Progress", font=dict(color=_FONT_COLOR, size=16)),
        xaxis=dict(
            range=[0, 100],
            title="Completion %",
            gridcolor=_GRID_COLOR,
            zerolinecolor=_GRID_COLOR,
            tickfont=dict(color=_FONT_COLOR),
        ),
        yaxis=dict(gridcolor=_GRID_COLOR, tickfont=dict(color=_FONT_COLOR)),
        barmode="overlay",
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Skill heatmap data
# ---------------------------------------------------------------------------

def compute_skill_heatmap_data(sessions: list) -> pd.DataFrame:
    """
    Build a pivot table of mean score by (role, question_type).

    Each session's scores_json is a list of eval dicts with keys:
        question_type (str) and score (float).

    Returns:
        pd.DataFrame with rows=role, columns=question_type.
        Returns an empty DataFrame if sessions is empty or no scores exist.
    """
    if not sessions:
        return pd.DataFrame()

    rows = []
    for session in sessions:
        role = session.get("role") or "Unknown"
        raw = session.get("scores_json")
        if not raw:
            continue
        try:
            evals = json.loads(raw) if isinstance(raw, str) else raw
        except (json.JSONDecodeError, TypeError):
            continue
        for ev in evals:
            q_type = ev.get("question_type") or ev.get("type") or "Unknown"
            score = ev.get("score")
            if score is not None:
                rows.append({"role": role, "question_type": str(q_type), "score": float(score)})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    pivot = df.pivot_table(index="role", columns="question_type", values="score", aggfunc="mean")
    return pivot
