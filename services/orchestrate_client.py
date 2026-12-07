"""
services/orchestrate_client.py
================================
IBM watsonx Orchestrate RAG Agent client for PrepWise AI.

Authentication: IBM Cloud IAM — exchanges IBM_CLOUD_API_KEY for a bearer token
then sends a structured payload to WATSONX_ORCHESTRATE_AGENT_URL.

Automatic mode detection:
  - LIVE RAG MODE  : IBM_CLOUD_API_KEY and WATSONX_ORCHESTRATE_AGENT_URL are set
  - DEMO MODE      : either variable is absent / set to placeholder text

The module never crashes on import.  All network errors are caught and fall
back to demo responses with a clear warning string returned to the caller.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Any

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration — read once at import time
# ---------------------------------------------------------------------------
# Both spellings are accepted so a .env written for either convention works: the
# canonical names first, then the IBM_WATSONX_ORCHESTRATE_AGENT_* aliases.
_IBM_API_KEY: str = (
    os.environ.get("IBM_CLOUD_API_KEY")
    or os.environ.get("IBM_WATSONX_ORCHESTRATE_AGENT_API_KEY")
    or ""
).strip()
_AGENT_URL: str = (
    os.environ.get("WATSONX_ORCHESTRATE_AGENT_URL")
    or os.environ.get("IBM_WATSONX_ORCHESTRATE_AGENT_URL")
    or ""
).strip()
_IAM_TOKEN_URL: str = "https://iam.cloud.ibm.com/identity/token"

# A cached (token, expiry_epoch) pair so we re-use tokens within their 1-hour lifetime
_token_cache: tuple[str, float] = ("", 0.0)

# Token limits — raised for full subscription (no Lite quota pressure)
_MAX_INPUT_TOKENS: int = 4096
_MAX_NEW_TOKENS: int = 1024


# ---------------------------------------------------------------------------
# Mode detection
# ---------------------------------------------------------------------------

def is_live_mode() -> bool:
    """Return True when valid credentials are present."""
    placeholder_fragments = ("your_", "placeholder", "example", "here")
    api_key_ok = bool(_IBM_API_KEY) and not any(
        f in _IBM_API_KEY.lower() for f in placeholder_fragments
    )
    url_ok = bool(_AGENT_URL) and _AGENT_URL.startswith("https://")
    return api_key_ok and url_ok


def get_mode_label() -> tuple[str, str]:
    """Return (label_html, inline_style) for the sidebar badge."""
    if is_live_mode():
        return (
            "🟢 LIVE ORCHESTRATE MODE",
            "background:rgba(34,197,94,0.12);border-color:rgba(34,197,94,0.4);color:#4ADE80;",
        )
    return (
        "🟡 DEMO MODE — offline canned responses",
        "background:rgba(245,158,11,0.12);border-color:rgba(245,158,11,0.4);color:#FCD34D;",
    )


# ---------------------------------------------------------------------------
# IAM token management
# ---------------------------------------------------------------------------

def _get_iam_token() -> str:
    """Fetch (or return cached) IBM Cloud IAM bearer token.

    Raises RuntimeError on network or auth failure.
    """
    global _token_cache
    token, expiry = _token_cache
    if token and time.time() < expiry - 60:   # 60-second safety margin
        return token

    try:
        import urllib.request
        import urllib.parse

        data = urllib.parse.urlencode({
            "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
            "apikey": _IBM_API_KEY,
        }).encode()

        req = urllib.request.Request(
            _IAM_TOKEN_URL,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode())

        new_token: str = payload["access_token"]
        expires_in: int = int(payload.get("expires_in", 3600))
        _token_cache = (new_token, time.time() + expires_in)
        logger.info("IAM token refreshed (expires in %ds).", expires_in)
        return new_token

    except Exception as exc:
        raise RuntimeError(f"IAM token fetch failed: {exc}") from exc


# ---------------------------------------------------------------------------
# Core API call
# ---------------------------------------------------------------------------

def _post_json(body: bytes, timeout: int) -> dict:
    """POST *body* to the configured agent endpoint and return the decoded JSON.

    Raises RuntimeError on any network / auth failure so callers can fall back.
    """
    import urllib.request

    req = urllib.request.Request(
        _agent_endpoint(),
        data=body,
        headers={
            "Authorization": f"Bearer {_get_iam_token()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def _call_agent(prompt: str, context: str = "", role: str = "") -> str:
    """Send *prompt* to the Orchestrate agent and return the text response.

    Uses the IBM watsonx Orchestrate `/v1/orchestrate/{agent_id}/chat/completions`
    REST API format (OpenAI-compatible chat completions).

    Raises RuntimeError on any network / API error so the caller can fall back.
    """
    system_prompt = (
        "You are PrepWise AI, a professional interview coaching assistant grounded in "
        "the IBM SkillsBuild career guidance framework.  Give concise, structured, "
        "actionable responses.  Never hallucinate job titles or company names.  "
        "If context is provided, ground your answer in it."
    )
    if role:
        system_prompt += f"  The candidate is preparing for the role: {role}."

    full_prompt = prompt
    if context:
        full_prompt = f"### Context\n{context}\n\n### Question\n{prompt}"

    # Build OpenAI-compatible chat completions payload
    body = json.dumps({
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": full_prompt},
        ],
        "stream": False,
        "max_tokens": _MAX_NEW_TOKENS,
        "temperature": 0.7,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
    }).encode()

    return _extract_text(_post_json(body, timeout=30))


def _agent_endpoint() -> str:
    """Return the normalised chat-completions URL for the configured agent.

    Documented shape: https://<host>/v1/orchestrate/<agent_id>/chat/completions
    """
    api_url = _AGENT_URL.rstrip("/")
    if not api_url.endswith("/chat/completions"):
        if "/v1/orchestrate/" not in api_url:
            raise RuntimeError(
                "WATSONX_ORCHESTRATE_AGENT_URL must be the full agent endpoint "
                "(https://<host>/v1/orchestrate/<agent_id>/chat/completions). "
                f"Got: {_AGENT_URL}"
            )
        api_url = api_url + "/chat/completions"
    return api_url


def _extract_text(result: dict) -> str:
    """Pull the assistant text out of an orchestrate chat-completions payload."""
    # Parse OpenAI-compatible response first
    if "choices" in result and result["choices"]:
        choice = result["choices"][0]
        if "message" in choice and "content" in choice["message"]:
            return choice["message"]["content"].strip()
        if "text" in choice:
            return choice["text"].strip()
    # Fallbacks for other Orchestrate response shapes
    if "generated_text" in result:
        return result["generated_text"].strip()
    if "output" in result:
        return str(result["output"]).strip()
    if "results" in result and result["results"]:
        return result["results"][0].get("generated_text", "").strip()
    return json.dumps(result)


def chat(messages: list[dict], system_prompt: str = "") -> str:
    """Send a full multi-turn message history to the agent.

    Unlike `query()` (one system message + one user message, rebuilt every
    call), this forwards the whole ``[{"role": ..., "content": ...}, ...]``
    list, so the agent sees what was said earlier in the conversation.

    Raises RuntimeError on any network / API error so the caller can fall back.
    """
    payload_messages: list[dict] = []
    if system_prompt:
        payload_messages.append({"role": "system", "content": system_prompt})
    for msg in messages:
        role = str(msg.get("role", "")).strip()
        content = str(msg.get("content", "")).strip()
        if role in ("user", "assistant") and content:
            payload_messages.append({"role": role, "content": content})
    if not payload_messages:
        raise RuntimeError("chat() needs at least one non-empty user/assistant message")

    body = json.dumps({
        "messages": payload_messages,
        "stream": False,
        "max_tokens": _MAX_NEW_TOKENS,
        "temperature": 0.7,
        "top_p": 0.9,
    }).encode()

    return _extract_text(_post_json(body, timeout=40))


# ---------------------------------------------------------------------------
# Demo responses
# ---------------------------------------------------------------------------

_DEMO_RESPONSES: dict[str, str] = {
    "questions": json.dumps([
        {"id": 1, "type": "technical",    "question": "Explain the difference between a stack and a queue.",            "hint": "Think LIFO vs FIFO",              "expected_keywords": ["LIFO", "FIFO", "push", "pop", "enqueue", "dequeue"]},
        {"id": 2, "type": "behavioral",   "question": "Describe a situation where you resolved a conflict within your team. Walk me through the Situation, your Task, the Actions you took, and the Result.",  "hint": "Use the STAR method: Situation → Task → Action → Result", "expected_keywords": ["situation", "task", "action", "result", "communication"]},
        {"id": 3, "type": "technical",    "question": "What is Big-O notation and why does it matter for production systems?", "hint": "Focus on time & space complexity and real-world impact", "expected_keywords": ["complexity", "O(n)", "O(log n)", "scalability", "efficiency"]},
        {"id": 4, "type": "situational",  "question": "How would you handle a critical production outage at 2 AM?",      "hint": "Incident management: triage → escalate → fix → post-mortem", "expected_keywords": ["on-call", "escalation", "RCA", "rollback", "monitoring"]},
        {"id": 5, "type": "technical",    "question": "Explain database indexing — when would you add an index and when would you avoid it?", "hint": "Consider B-trees, write overhead, and cardinality", "expected_keywords": ["B-tree", "query speed", "write overhead", "cardinality", "selectivity"]},
        {"id": 6, "type": "behavioral",   "question": "Tell me about a project where you had to learn a new technology under a tight deadline. What was the Situation, what was your Task, what Actions did you take, and what was the Result?", "hint": "Highlight adaptability and self-directed learning", "expected_keywords": ["learning", "deadline", "self-study", "outcome", "feedback"]},
        {"id": 7, "type": "role_specific","question": "How do you approach designing a RESTful API for a high-traffic service?", "hint": "Cover principles, versioning, rate-limiting, and caching", "expected_keywords": ["REST", "stateless", "HTTP verbs", "versioning", "pagination", "rate-limit"]},
    ]),
    "evaluation": json.dumps({
        "score": 7.5,
        "feedback": "Good answer demonstrating solid understanding. The structure was clear and terminology was used correctly. Consider adding concrete metrics and quantifying business impact.",
        "strengths": ["Clear logical structure", "Correct terminology used", "Real-world example included"],
        "improvements": ["Quantify the outcome with metrics", "Address edge cases or failure scenarios", "Add delivery context — what trade-offs did you consider?"],
        "keywords_hit": ["LIFO", "stack", "queue"],
        "model_answer": "A strong answer defines LIFO vs FIFO with concrete examples (call stack vs print queue), explains the underlying array/linked-list implementations, and discusses time complexities (O(1) push/pop/enqueue/dequeue).",
        "delivery_tips": ["Speak at 120-150 wpm — pause after key points.", "Use signposting: 'The core difference is...', 'A concrete example would be...'", "Draw a mental diagram aloud to show visual thinking."],
        "star_assessment": {},
    }),
    "analysis": json.dumps({
        "present_skills": ["Python", "SQL", "Git", "REST APIs", "Agile"],
        "missing_skills": ["Kubernetes", "CI/CD", "System Design", "AWS"],
        "fit_score": 68,
        "summary": "Your resume shows strong Python and SQL skills with a solid foundation in version control and API development. Key gaps for a Software Engineer role include cloud platform experience, container orchestration, and distributed systems design.",
        "recommendations": [
            "Earn an AWS Cloud Practitioner certification (4-6 weeks, free tier available).",
            "Build a CI/CD pipeline on a personal project using GitHub Actions.",
            "Study system design via 'Designing Data-Intensive Applications' (Kleppmann).",
            "Complete a Docker + Kubernetes hands-on course on Coursera or IBM SkillsBuild.",
        ],
        "cultural_fit_note": "Emphasise ownership, collaborative problem-solving, and bias-for-action in your interview narratives.",
    }),
    "roadmap": json.dumps([
        {"task_title": "Complete AWS Cloud Practitioner Certification",        "resource_url": "https://aws.amazon.com/certification/certified-cloud-practitioner/", "priority": "High",   "estimated_days": 30, "topic": "Cloud"},
        {"task_title": "Study System Design Fundamentals (Primer)",             "resource_url": "https://github.com/donnemartin/system-design-primer",                 "priority": "High",   "estimated_days": 21, "topic": "System Design"},
        {"task_title": "LeetCode Top 75 Problems",                              "resource_url": "https://leetcode.com/studyplan/leetcode-75/",                         "priority": "High",   "estimated_days": 45, "topic": "Algorithms"},
        {"task_title": "Docker & Kubernetes Crash Course",                      "resource_url": "https://www.youtube.com/watch?v=X48VuDVv0do",                         "priority": "Medium", "estimated_days": 14, "topic": "DevOps"},
        {"task_title": "Read Designing Data-Intensive Applications",            "resource_url": "https://dataintensive.net/",                                          "priority": "Medium", "estimated_days": 30, "topic": "System Design"},
        {"task_title": "IBM SkillsBuild: AI Fundamentals",                      "resource_url": "https://skillsbuild.org/",                                            "priority": "Low",    "estimated_days": 7,  "topic": "AI/ML"},
    ]),
    "model_answer": (
        "A strong answer to this question would: (1) define the core concept clearly in one sentence, "
        "(2) provide a concrete real-world example from professional experience, "
        "(3) explain trade-offs or edge cases, and (4) quantify the impact where possible."
    ),
    "delivery_tips": json.dumps([
        "Structure your answer: state your main point first, then support with evidence.",
        "Speak at a measured pace (120-150 wpm) — pause after key transitions.",
        "Use signposting language: 'The key insight here is...', 'To give a concrete example...'",
        "In video interviews: look into the camera, not the screen, to simulate eye contact.",
        "If you need a moment to think, say 'Let me think through that...' — silence is worse than pausing.",
    ]),
}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def query(
    prompt: str,
    context: str = "",
    role: str = "",
    company: str = "",
    industry: str = "",
    experience_level: str = "",
    task_type: str = "analysis",
) -> tuple[str, bool]:
    """Send *prompt* to the Orchestrate agent and return ``(response_text, is_live)``.

    Parameters
    ----------
    prompt           : The user/system prompt text.
    context          : Optional RAG-retrieved context to ground the response.
    role             : Optional target job role (passed to system prompt).
    company          : Optional target company name (passed to system prompt).
    industry         : Optional industry context.
    experience_level : Optional seniority level.
    task_type        : Key into _DEMO_RESPONSES for offline fallback
                       ("questions", "evaluation", "analysis", "roadmap",
                        "model_answer", "delivery_tips").

    Returns
    -------
    (response_text: str, is_live: bool)
    ``is_live=True`` means the response came from the live Orchestrate API.
    """
    if is_live_mode():
        try:
            # Build enriched role context for the system prompt
            enriched_role = " | ".join(filter(None, [
                role,
                f"{experience_level} level" if experience_level else "",
                f"{industry} industry" if industry else "",
                f"interviewing at {company}" if company else "",
            ]))
            text = _call_agent(prompt, context=context, role=enriched_role)
            return text, True
        except Exception as exc:
            logger.warning("Orchestrate API call failed (%s); falling back to demo.", exc)

    # Demo / fallback path
    response = _DEMO_RESPONSES.get(task_type, _DEMO_RESPONSES["analysis"])
    return response, False
