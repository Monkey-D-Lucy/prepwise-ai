"""
src/watsonx_client.py
IBM watsonx.ai client wrapper for PrepWise AI.

Safe to import without IBM credentials — credential validation is deferred to
the first actual get_client() call.  When DEMO_MODE=true the module never
contacts watsonx at all.
"""

import logging
import os

from dotenv import load_dotenv

# Load .env at module-import time (no-op if file is absent or vars already set)
load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
# Full subscription: use the full Granite 3 8B Instruct model for best quality.
# Switch back to "ibm/granite-4-h-small" if you want faster / cheaper responses.
MODEL_ID = "ibm/granite-4.0-h-small"

DEFAULT_PARAMS: dict = {
    "max_new_tokens": 2048,   # doubled — full subscription has no tight token cap
    "temperature": 0.7,
    "top_p": 0.95,
    "repetition_penalty": 1.1,
}

# ---------------------------------------------------------------------------
# Demo mode canned responses
# ---------------------------------------------------------------------------
DEMO_RESPONSES: dict[str, str] = {
    "questions": """\
[
  {"id": 1, "type": "technical", "question": "Explain the difference between a list and a tuple in Python.", "hint": "Think about mutability.", "expected_keywords": ["mutable", "immutable", "hashable"]},
  {"id": 2, "type": "technical", "question": "What is the time complexity of binary search?", "hint": "Consider how the search space shrinks.", "expected_keywords": ["O(log n)", "logarithmic", "sorted"]},
  {"id": 3, "type": "technical", "question": "Describe the SOLID principles in software design.", "hint": "Each letter stands for a principle.", "expected_keywords": ["Single Responsibility", "Open/Closed", "Liskov", "Interface Segregation", "Dependency Inversion"]},
  {"id": 4, "type": "behavioral", "question": "Tell me about a time you resolved a conflict within your team.", "hint": "Use the STAR method.", "expected_keywords": ["situation", "action", "result", "communication"]},
  {"id": 5, "type": "behavioral", "question": "Describe a situation where you had to meet a tight deadline.", "hint": "Focus on prioritisation.", "expected_keywords": ["priority", "deadline", "delivered", "communication"]},
  {"id": 6, "type": "situational", "question": "If a critical production bug was reported 1 hour before a major release, what would you do?", "hint": "Consider rollback and stakeholder communication.", "expected_keywords": ["rollback", "hotfix", "stakeholders", "triage"]},
  {"id": 7, "type": "role_specific", "question": "How would you design a URL shortening service?", "hint": "Think about scalability and hash collisions.", "expected_keywords": ["hashing", "database", "redirect", "collision", "cache"]}
]""",

    "evaluation": """\
{
  "score": 7.5,
  "feedback": "Good answer demonstrating solid understanding of the core concepts. The response was well-structured and covered the main points effectively.",
  "strengths": ["Clear explanation", "Used relevant examples", "Addressed the key requirements"],
  "improvements": ["Could expand on edge cases", "Adding complexity analysis would strengthen the answer"],
  "keywords_hit": ["mutable", "immutable"]
}""",

    "roadmap": """\
[
  {"task_title": "Complete Python Data Structures course", "resource_url": "https://realpython.com/python-data-structures/", "priority": "High", "estimated_days": 7, "topic": "Data Structures"},
  {"task_title": "Practice 20 LeetCode Medium problems", "resource_url": "https://leetcode.com/problemset/", "priority": "High", "estimated_days": 14, "topic": "Algorithms"},
  {"task_title": "Study System Design fundamentals", "resource_url": "https://github.com/donnemartin/system-design-primer", "priority": "Medium", "estimated_days": 10, "topic": "System Design"},
  {"task_title": "Review SOLID principles with hands-on examples", "resource_url": "https://refactoring.guru/design-patterns", "priority": "Medium", "estimated_days": 5, "topic": "Software Design"},
  {"task_title": "Mock behavioral interviews using STAR method", "resource_url": "https://www.themuse.com/advice/star-interview-method", "priority": "Low", "estimated_days": 3, "topic": "Behavioral"}
]""",

    "analysis": """\
{
  "present_skills": ["Python", "SQL", "Git", "REST APIs", "Agile"],
  "missing_skills": ["Kubernetes", "CI/CD pipelines", "System Design", "Cloud Platforms"],
  "fit_score": 62,
  "summary": "Your profile shows a solid foundation in core programming and version control. To strengthen your candidacy for this role, focus on cloud infrastructure skills and distributed systems design. Your Python proficiency is a strong asset that can be built upon."
}""",

    "gap_analysis": """\
{
  "present_skills": ["Python", "SQL", "Git", "REST APIs", "Agile"],
  "missing_skills": ["Kubernetes", "CI/CD pipelines", "System Design", "Cloud Platforms"],
  "fit_score": 62,
  "summary": "Moderate fit. Key gaps are in cloud-native tooling and system design. Recommend a focused 4-week upskilling plan."
}""",

    "requirements": """\
{
  "required_skills": ["Python", "SQL", "System Design", "Cloud (AWS/GCP/Azure)", "Docker", "Kubernetes"],
  "years_of_experience": 3,
  "key_responsibilities": [
    "Design and implement scalable backend services",
    "Collaborate with cross-functional teams",
    "Write clean, maintainable code with comprehensive tests",
    "Participate in code reviews and architectural discussions"
  ]
}""",
}

# ---------------------------------------------------------------------------
# Module-level client cache
# ---------------------------------------------------------------------------
_client = None


def is_demo_mode() -> bool:
    """Return True if DEMO_MODE environment variable is set to a truthy value."""
    return os.getenv("DEMO_MODE", "false").strip().lower() in ("true", "1", "yes")


def get_client():
    """
    Return a cached ModelInference instance.

    Raises EnvironmentError if any required credential is absent.
    """
    global _client
    if _client is not None:
        return _client

    # Import here so the module loads cleanly even when the SDK is absent or
    # credentials are missing — ImportError / misconfiguration surfaces only
    # when the caller actually needs a live client.
    try:
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models import ModelInference
    except ImportError as exc:
        raise ImportError(
            "ibm-watsonx-ai package is not installed. "
            "Run: pip install ibm-watsonx-ai"
        ) from exc

    api_key = os.getenv("IBM_WATSONX_API_KEY", "").strip()
    url = os.getenv("IBM_WATSONX_URL", "").strip()
    project_id = os.getenv("IBM_WATSONX_PROJECT_ID", "").strip()

    missing = [name for name, val in [
        ("IBM_WATSONX_API_KEY", api_key),
        ("IBM_WATSONX_URL", url),
        ("IBM_WATSONX_PROJECT_ID", project_id),
    ] if not val]

    if missing:
        raise EnvironmentError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Set them in your .env file or export them before running."
        )

    credentials = Credentials(url=url, api_key=api_key)
    _client = ModelInference(
        model_id=MODEL_ID,
        credentials=credentials,
        project_id=project_id,
    )
    logger.info("watsonx ModelInference client initialised (model=%s)", MODEL_ID)
    return _client


def generate_text(prompt: str, params: dict = None) -> str:
    """
    Generate text from the LLM.

    Priority order:
      1. DEMO_MODE canned responses         — when DEMO_MODE=true (blocks ALL network calls)
      2. IBM watsonx Orchestrate RAG Agent  — when IBM_CLOUD_API_KEY +
         WATSONX_ORCHESTRATE_AGENT_URL are set (services/orchestrate_client.py)
      3. IBM watsonx.ai Granite SDK         — when IBM_WATSONX_* vars are set
      4. Fallback apology response

    Args:
        prompt: The full prompt string to send.
        params: Optional dict of generation parameters (Granite SDK only).

    Returns:
        Generated text as a plain string.
    """
    # --- Priority 1: DEMO_MODE canned responses (blocks all network calls) ---
    if is_demo_mode():
        return _pick_demo_response(prompt)

    # --- Priority 2: watsonx Orchestrate RAG Agent ---
    try:
        from services.orchestrate_client import is_live_mode as _orch_live, query as _orch_query
        if _orch_live():
            task_type = _infer_task_type(prompt)
            text, _live = _orch_query(prompt=prompt, task_type=task_type)
            logger.info("generate_text: routed to Orchestrate (task=%s)", task_type)
            return text
    except Exception as exc:
        logger.warning("Orchestrate routing check failed (%s); falling through to Granite.", exc)

    # --- Priority 3: watsonx.ai Granite SDK ---
    text, error = _granite_text(prompt, params)
    if text is not None:
        return text

    try:
        import streamlit as st
        st.warning(f"⚠️ LLM call failed: {error}. Using fallback response.")
    except Exception:  # noqa: BLE001
        pass
    return (
        "I'm sorry, I was unable to generate a response at this time. "
        "Please check your IBM watsonx.ai credentials or enable DEMO_MODE."
    )


def _granite_text(prompt: str, params: dict | None = None) -> tuple[str | None, str]:
    """Call the Granite model directly. Returns ``(text, error)``; text is None on failure."""
    merged_params = {**DEFAULT_PARAMS, **(params or {})}
    try:
        result = get_client().generate_text(prompt=prompt, params=merged_params)
    except Exception as exc:  # noqa: BLE001
        logger.error("watsonx generate_text failed: %s", exc, exc_info=True)
        return None, str(exc)
    if isinstance(result, dict):
        return str(result.get("generated_text", result)), ""
    return str(result), ""


def chat_messages(messages: list[dict], system_prompt: str = "") -> tuple[str, bool]:
    """Send a multi-turn conversation and return ``(text, is_live)``.

    Routing mirrors :func:`generate_text`: Orchestrate first (with the full
    ``messages`` array preserved), then the watsonx.ai Granite SDK (history
    flattened into one transcript), then ``("", False)`` so the caller can use
    its own demo fallback.

    DEMO_MODE never touches the network and always returns ``("", False)``.
    """
    clean = [
        m for m in messages
        if str(m.get("role", "")) in ("user", "assistant") and str(m.get("content", "")).strip()
    ]
    if not clean or is_demo_mode():
        return "", False

    # --- Priority 1: Orchestrate with real message history ---
    try:
        from services.orchestrate_client import chat as _orch_chat, is_live_mode as _orch_live
        if _orch_live():
            return _orch_chat(clean, system_prompt=system_prompt), True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Orchestrate multi-turn chat failed (%s); trying Granite.", exc)

    # --- Priority 2: Granite SDK — history flattened into one prompt ---
    transcript = "\n".join(
        f"{'Candidate' if m['role'] == 'user' else 'Interviewer'}: {m['content']}" for m in clean
    )
    prompt = (system_prompt + "\n\n" if system_prompt else "") + transcript
    text, error = _granite_text(prompt)
    if text is None:
        logger.warning("chat_messages: no backend produced a reply (%s).", error)
        return "", False
    return text, True


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _infer_task_type(prompt: str) -> str:
    """Map a prompt string to an orchestrate_client task_type key."""
    p = prompt.lower()
    if any(k in p for k in ("generate", "question", "interview question", "quiz")):
        return "questions"
    if any(k in p for k in ("evaluat", "assess", "score", "feedback")):
        return "evaluation"
    if any(k in p for k in ("roadmap", "learning plan", "upskill", "study plan")):
        return "roadmap"
    if any(k in p for k in ("gap", "missing skill")):
        return "roadmap"
    if any(k in p for k in ("requirement", "job description", "jd")):
        return "analysis"
    return "analysis"


def _pick_demo_response(prompt: str) -> str:
    """Return the most relevant DEMO_RESPONSES entry based on prompt keywords."""
    prompt_lower = prompt.lower()

    keyword_map = {
        "questions": ["generate", "question", "interview question", "quiz"],
        "evaluation": ["evaluat", "assess", "score", "feedback", "answer"],
        "roadmap": ["roadmap", "learning plan", "upskill", "study plan"],
        "analysis": ["analyz", "resume", "skills", "fit score"],
        "gap_analysis": ["gap", "missing skill", "gap analysis"],
        "requirements": ["requirement", "job description", "jd", "responsibilities"],
    }

    for key, keywords in keyword_map.items():
        if any(kw in prompt_lower for kw in keywords):
            return DEMO_RESPONSES[key]

    # Default fallback
    return DEMO_RESPONSES["evaluation"]


# ---------------------------------------------------------------------------
# Mode label for sidebar
# ---------------------------------------------------------------------------
def get_mode_label() -> tuple[str, str]:
    """Return (label_html, inline_style) for the sidebar badge.

    Reflects the actual routing priority:
    1. DEMO_MODE → "🟡 DEMO MODE"
    2. Orchestrate live → "🟢 LIVE ORCHESTRATE MODE"
    3. watsonx.ai Granite → "🟢 LIVE WATSONX MODE"
    """
    if is_demo_mode():
        return (
            "🟡 DEMO MODE",
            "background:rgba(245,158,11,0.12);border-color:rgba(245,158,11,0.4);color:#FCD34D;",
        )
    try:
        from services.orchestrate_client import is_live_mode as _orch_live
        if _orch_live():
            return (
                "🟢 LIVE ORCHESTRATE MODE",
                "background:rgba(34,197,94,0.12);border-color:rgba(34,197,94,0.4);color:#4ADE80;",
            )
    except Exception:
        pass
    return (
        "🟢 LIVE WATSONX MODE",
        "background:rgba(34,197,94,0.12);border-color:rgba(34,197,94,0.4);color:#4ADE80;",
    )
