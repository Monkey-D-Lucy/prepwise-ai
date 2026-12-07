"""
src/interview_agent.py
Interview Agent & Question Generator for PrepWise AI.

Orchestrates the full mock interview flow:
  - generate_questions  — RAG-grounded, role/company/industry-specific question generation
  - evaluate_answer     — per-answer scoring with model answers, delivery tips, STAR feedback
  - score_session       — aggregate session scoring with verdict and next steps
  - generate_roadmap    — personalised learning roadmap from skill gaps

All LLM calls go through src.watsonx_client.generate_text() which routes through:
  Priority 1 → IBM watsonx Orchestrate RAG Agent (when credentials present)
  Priority 2 → IBM watsonx.ai Granite SDK
  Priority 3 → DEMO_MODE canned responses

All RAG calls go through src.rag_engine.retrieve_context / augment_prompt.
This module is stateless; session state lives in app.py via st.session_state.
"""

from __future__ import annotations

import json
import logging
import re
from statistics import mean
from typing import Any

from src.watsonx_client import generate_text, is_demo_mode, chat_messages
from src.rag_engine import retrieve_context, augment_prompt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Question type distribution for a standard 7-question session
_DEFAULT_DISTRIBUTION = [
    "technical",
    "technical",
    "technical",
    "behavioral",
    "behavioral",
    "situational",
    "role_specific",
]

_REQUIRED_QUESTION_KEYS = {"id", "type", "question", "hint", "expected_keywords"}
_REQUIRED_EVAL_KEYS = {"score", "feedback", "strengths", "improvements", "keywords_hit"}

# System prompts for the multi-turn (history-preserving) calls
_FOLLOWUP_SYSTEM = (
    "You are a senior interviewer running a live mock interview. You have just heard the "
    "candidate's answer and want to probe deeper. Ask short, specific questions that quote "
    "or reference what the candidate actually said — never generic questions, never a new topic."
)

_STUDY_BUDDY_SYSTEM = (
    "You are PrepWise AI, an interview-preparation coach. Answer the candidate's doubt "
    "concisely and practically, using the retrieved reference material when it is relevant. "
    "Use short paragraphs or bullets, give one concrete example, and never invent facts."
)

# Verdict thresholds
_VERDICT_MAP = [
    (8.0, "Excellent"),
    (6.0, "Good"),
    (4.0, "Needs Work"),
    (0.0, "Insufficient"),
]

# ---------------------------------------------------------------------------
# Demo-mode canned data
# ---------------------------------------------------------------------------

_DEMO_QUESTIONS: list[dict] = [
    {
        "id": 1,
        "type": "technical",
        "question": "Explain the difference between a list and a tuple in Python.",
        "hint": "Think about mutability and use cases.",
        "expected_keywords": ["mutable", "immutable", "hashable", "tuple", "list"],
    },
    {
        "id": 2,
        "type": "technical",
        "question": "What is the time complexity of binary search and why?",
        "hint": "Consider how the search space shrinks with each comparison.",
        "expected_keywords": ["O(log n)", "logarithmic", "sorted", "divide", "half"],
    },
    {
        "id": 3,
        "type": "technical",
        "question": "Describe the SOLID principles in object-oriented design.",
        "hint": "Each letter represents a distinct design principle.",
        "expected_keywords": [
            "Single Responsibility",
            "Open/Closed",
            "Liskov",
            "Interface Segregation",
            "Dependency Inversion",
        ],
    },
    {
        "id": 4,
        "type": "behavioral",
        "question": "Tell me about a time you resolved a conflict within your team.",
        "hint": "Use the STAR method: Situation, Task, Action, Result.",
        "expected_keywords": ["situation", "action", "result", "communication", "conflict"],
    },
    {
        "id": 5,
        "type": "behavioral",
        "question": "Describe a situation where you had to deliver under a tight deadline.",
        "hint": "Focus on how you prioritised tasks and communicated progress.",
        "expected_keywords": ["priority", "deadline", "delivered", "communication", "scope"],
    },
    {
        "id": 6,
        "type": "situational",
        "question": (
            "A critical production bug is reported 1 hour before a major release. "
            "Walk me through exactly what you would do."
        ),
        "hint": "Think about rollback options and stakeholder communication.",
        "expected_keywords": ["rollback", "hotfix", "stakeholders", "triage", "notify"],
    },
    {
        "id": 7,
        "type": "role_specific",
        "question": "How would you design a URL shortening service at scale?",
        "hint": "Consider hashing strategy, database choice, and cache layer.",
        "expected_keywords": ["hashing", "database", "redirect", "collision", "cache", "CDN"],
    },
]

_DEMO_EVALUATION: dict = {
    "score": 7.5,
    "feedback": (
        "Good answer demonstrating solid understanding of the core concepts. "
        "The response was well-structured and covered the main points effectively."
    ),
    "strengths": [
        "Clear, concise explanation",
        "Used a relevant real-world example",
        "Addressed the key requirements",
    ],
    "improvements": [
        "Could expand on edge cases or failure scenarios",
        "Adding time/space complexity analysis would strengthen the answer",
    ],
    "keywords_hit": ["mutable", "immutable"],
}

_DEMO_ROADMAP: list[dict] = [
    {
        "task_title": "Master Python Data Structures & Algorithms",
        "resource_url": "https://realpython.com/python-data-structures/",
        "priority": "High",
        "estimated_days": 7,
        "topic": "Data Structures",
    },
    {
        "task_title": "Practice 20 LeetCode Medium problems",
        "resource_url": "https://leetcode.com/problemset/",
        "priority": "High",
        "estimated_days": 14,
        "topic": "Algorithms",
    },
    {
        "task_title": "Study System Design fundamentals",
        "resource_url": "https://github.com/donnemartin/system-design-primer",
        "priority": "Medium",
        "estimated_days": 10,
        "topic": "System Design",
    },
    {
        "task_title": "Review SOLID principles with hands-on examples",
        "resource_url": "https://refactoring.guru/design-patterns",
        "priority": "Medium",
        "estimated_days": 5,
        "topic": "Software Design",
    },
    {
        "task_title": "SQL deep-dive: window functions and query optimisation",
        "resource_url": "https://mode.com/sql-tutorial/",
        "priority": "Medium",
        "estimated_days": 5,
        "topic": "SQL",
    },
    {
        "task_title": "Mock behavioral interviews using the STAR method",
        "resource_url": "https://www.themuse.com/advice/star-interview-method",
        "priority": "Low",
        "estimated_days": 3,
        "topic": "Behavioral",
    },
    {
        "task_title": "Docker & container fundamentals (YouTube crash course)",
        "resource_url": "https://www.youtube.com/watch?v=fqMOX6JJhGo",
        "priority": "Low",
        "estimated_days": 2,
        "topic": "DevOps",
    },
]


# ---------------------------------------------------------------------------
# Internal JSON parsing helpers
# ---------------------------------------------------------------------------

def _parse_json_response(response: str) -> Any:
    """
    Try to extract a JSON value from an LLM response string.

    Strategy:
      1. Direct json.loads()
      2. Regex-extract first JSON array  \\[.*\\]  (DOTALL)
      3. Regex-extract first JSON object \\{.*\\}  (DOTALL)

    Returns the parsed Python object, or None on complete failure.
    """
    text = response.strip()

    # Strategy 1 — direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2 — extract JSON array
    array_match = re.search(r"\[.*\]", text, re.DOTALL)
    if array_match:
        try:
            return json.loads(array_match.group())
        except json.JSONDecodeError:
            pass

    # Strategy 3 — extract JSON object
    obj_match = re.search(r"\{.*\}", text, re.DOTALL)
    if obj_match:
        try:
            return json.loads(obj_match.group())
        except json.JSONDecodeError:
            pass

    logger.warning("_parse_json_response: could not extract JSON from LLM output.")
    return None


def _validate_question(q: Any) -> bool:
    """Return True if *q* is a dict containing all required question keys."""
    return isinstance(q, dict) and _REQUIRED_QUESTION_KEYS.issubset(q.keys())


def _validate_evaluation(e: Any) -> bool:
    """Return True if *e* is a dict containing all required evaluation keys."""
    return isinstance(e, dict) and _REQUIRED_EVAL_KEYS.issubset(e.keys())


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_questions(
    role: str,
    difficulty: str,
    skills: list[str],
    num_q: int = 7,
    company: str = "",
    industry: str = "",
    experience_level: str = "",
) -> list[dict]:
    """
    Generate a list of interview questions grounded in RAG context.

    Parameters
    ----------
    role             : Target job role, e.g. "Software Engineer".
    difficulty       : Session difficulty: "Easy", "Medium", "Hard".
    skills           : Candidate skills to tailor questions toward.
    num_q            : Number of questions to generate (default 7).
    company          : Optional target company name for company-specific patterns.
    industry         : Optional industry for domain context (e.g. "FinTech", "Healthcare").
    experience_level : Optional seniority hint (e.g. "Junior", "Mid", "Senior", "Lead").

    Returns
    -------
    List of question dicts with keys:
      id, type, question, hint, expected_keywords.
    Falls back to demo questions in DEMO_MODE or on parse failure.
    """
    if is_demo_mode():
        logger.info("DEMO_MODE: returning pre-canned questions.")
        return _DEMO_QUESTIONS[:num_q]

    # --- RAG grounding ---
    rag_query = " ".join(filter(None, [role, difficulty, industry]))
    context_chunks = retrieve_context(query=rag_query, role=role, top_k=5)

    # --- Determine question type distribution ---
    if num_q == 7:
        distribution = _DEFAULT_DISTRIBUTION[:]
    else:
        types_cycle = ["technical", "technical", "technical",
                       "behavioral", "behavioral", "situational", "role_specific"]
        distribution = [types_cycle[i % len(types_cycle)] for i in range(num_q)]

    dist_summary = ", ".join(
        f"{v} {k}" for k, v in sorted(
            {t: distribution.count(t) for t in set(distribution)}.items()
        )
    )
    skills_str = ", ".join(skills) if skills else role

    # --- Build enriched context header ---
    context_lines = [f"Role: {role}", f"Difficulty: {difficulty}"]
    if company:
        context_lines.append(f"Target Company: {company}")
    if industry:
        context_lines.append(f"Industry: {industry}")
    if experience_level:
        context_lines.append(f"Seniority Level: {experience_level}")
    context_header = "\n".join(context_lines)

    # --- Difficulty-calibrated instructions ---
    difficulty_instruction = {
        "Easy":   "Focus on foundational concepts and straightforward scenarios. "
                  "Avoid obscure edge cases.",
        "Medium": "Include moderate complexity. Mix conceptual and applied questions. "
                  "Some questions should require multi-step reasoning.",
        "Hard":   "Include advanced system-design, edge-case, and trade-off questions. "
                  "Expect Senior-level depth and nuance.",
    }.get(difficulty, "")

    # --- Company-specific instruction ---
    company_instruction = ""
    if company:
        company_instruction = (
            f"\nThis interview is specifically for {company}. "
            "Include at least one question reflecting the company's known interview style "
            "(e.g. scale challenges, culture fit, domain-specific technology stack)."
        )

    base_prompt = (
        f"You are an expert technical interviewer.\n"
        f"{context_header}\n"
        f"Candidate skills: {skills_str}.\n\n"
        f"{difficulty_instruction}{company_instruction}\n\n"
        f"Generate exactly {num_q} interview questions with this distribution: "
        f"{dist_summary}.\n\n"
        "For behavioral questions, frame them in STAR format "
        "(Situation, Task, Action, Result).\n\n"
        "Return ONLY a valid JSON array — no markdown, no explanations. "
        "Each element must have exactly these fields:\n"
        '  "id"                (integer, 1-based),\n'
        '  "type"              (one of: technical, behavioral, situational, role_specific),\n'
        '  "question"          (string — the full question text),\n'
        '  "hint"              (string — a brief coaching hint for the candidate),\n'
        '  "expected_keywords" (array of 3-6 strings the ideal answer should contain).\n\n'
        "JSON array:"
    )

    prompt = augment_prompt(base_prompt, context_chunks)
    response = generate_text(prompt)

    parsed = _parse_json_response(response)
    if not isinstance(parsed, list):
        logger.warning("generate_questions: LLM did not return a JSON array; using demo fallback.")
        return _DEMO_QUESTIONS[:num_q]

    valid_questions = [q for q in parsed if _validate_question(q)]
    if not valid_questions:
        logger.warning("generate_questions: no valid questions after validation; using demo fallback.")
        return _DEMO_QUESTIONS[:num_q]

    logger.info("generate_questions: %d valid questions for role=%s company=%s.",
                len(valid_questions), role, company or "—")
    return valid_questions[:num_q]


def evaluate_answer(
    question: dict,
    answer: str,
    retrieved_context: list[str],
    role: str = "",
    experience_level: str = "",
    followups: list[dict] | None = None,
) -> dict:
    """
    Evaluate a candidate's answer with multi-dimensional feedback.

    Parameters
    ----------
    question          : Question dict (keys: question, hint, expected_keywords, type).
    answer            : The candidate's raw answer string.
    retrieved_context : RAG context chunks for grounded evaluation.
    role              : Optional role context for calibrated scoring.
    experience_level  : Optional seniority for calibrated expectations.

    Returns
    -------
    Dict with keys:
      score (float 0–10), feedback, strengths, improvements, keywords_hit,
      model_answer (ideal answer outline), delivery_tips (tone/pacing/confidence),
      star_assessment (for behavioral questions), question_type.
    """
    q_type = question.get("type", "unknown")

    # Empty / blank answer short-circuit
    if not answer or not answer.strip():
        return {
            "score": 0.0,
            "feedback": "No answer provided.",
            "strengths": [],
            "improvements": ["Please provide an answer to receive feedback."],
            "keywords_hit": [],
            "model_answer": "",
            "delivery_tips": [],
            "star_assessment": {},
            "question_type": q_type,
        }

    if is_demo_mode():
        result = dict(_DEMO_EVALUATION)
        result["question_type"] = q_type
        result["model_answer"] = (
            "A strong answer would begin by clearly defining the concept, "
            "provide a concrete example from professional experience, "
            "and conclude with the business impact or lesson learned."
        )
        result["delivery_tips"] = [
            "Speak at a measured pace — 120-150 words per minute is ideal.",
            "Use signposting phrases like 'First...', 'The key point here...'",
            "Maintain confident eye contact (or camera eye contact in video interviews).",
        ]
        result["star_assessment"] = (
            {"situation": "Provided", "task": "Clear", "action": "Detailed", "result": "Quantified"}
            if q_type == "behavioral" else {}
        )
        return result

    expected_kw = question.get("expected_keywords", [])
    hint = question.get("hint", "")
    q_text = question.get("question", "")
    context_block = "\n".join(retrieved_context) if retrieved_context else "No additional context."

    # Role/level calibration
    calibration = ""
    if role or experience_level:
        level_str = experience_level or "Mid-level"
        role_str  = role or "the target role"
        calibration = (
            f"\nCalibrate your scoring for a {level_str} {role_str} candidate. "
            f"Expectations should be appropriate for that seniority."
        )

    # Probing follow-ups asked during this question (candidate's own words)
    followup_block = ""
    if followups:
        exchanges = "\n".join(
            f"Follow-up: {f.get('question', '')}\nCandidate: {f.get('answer') or '(no answer)'}"
            for f in followups
            if f.get("question") or f.get("answer")
        )
        if exchanges:
            followup_block = (
                "\nProbing follow-ups asked after the main answer, and the candidate's replies:\n"
                f"{exchanges}\n"
                "Weigh how well the candidate handled these follow-ups (depth, consistency, "
                "specificity) when scoring and writing feedback.\n"
            )

    # STAR-specific instruction for behavioral questions
    star_instruction = ""
    if q_type == "behavioral":
        star_instruction = (
            "\nThis is a behavioral question. Additionally assess whether the candidate used "
            "the STAR method: score each component (Situation, Task, Action, Result) as "
            "'Provided', 'Partial', or 'Missing' and include in star_assessment."
        )

    base_prompt = (
        f"You are an expert interview coach and assessor.{calibration}\n\n"
        f"Question ({q_type}): {q_text}\n"
        f"Coaching hint: {hint}\n"
        f"Expected keywords: {', '.join(expected_kw)}\n\n"
        f"Reference context (RAG-retrieved):\n{context_block}\n\n"
        f"Candidate's answer:\n{answer}\n\n"
        f"{followup_block}"
        f"{star_instruction}\n"
        "Return ONLY a valid JSON object with these exact keys — no markdown:\n"
        '  "score"           (float 0.0–10.0 — overall quality),\n'
        '  "feedback"        (string — 2-4 sentences: content, structure, relevance),\n'
        '  "strengths"       (array of strings — 2-3 specific things done well),\n'
        '  "improvements"    (array of strings — 2-3 concrete, actionable improvements),\n'
        '  "keywords_hit"    (array of strings — expected keywords present in the answer),\n'
        '  "model_answer"    (string — 2-3 sentence outline of an ideal answer for reference),\n'
        '  "delivery_tips"   (array of strings — 2-3 tips on tone, pacing, confidence, structure),\n'
        '  "star_assessment" (object with keys situation/task/action/result, '
        'each "Provided"/"Partial"/"Missing" — empty {} for non-behavioral questions).\n\n'
        "JSON object:"
    )

    response = generate_text(base_prompt)
    parsed = _parse_json_response(response)

    if not _validate_evaluation(parsed):
        logger.warning("evaluate_answer: invalid LLM response; using demo evaluation.")
        result = dict(_DEMO_EVALUATION)
        result["question_type"] = q_type
        result["model_answer"] = ""
        result["delivery_tips"] = []
        result["star_assessment"] = {}
        return result

    # Clamp score
    try:
        raw_score = float(parsed["score"])
    except (TypeError, ValueError):
        raw_score = 5.0
    parsed["score"] = max(0.0, min(10.0, raw_score))

    # Ensure new fields exist even if LLM omitted them
    parsed.setdefault("model_answer", "")
    parsed.setdefault("delivery_tips", [])
    parsed.setdefault("star_assessment", {})
    parsed["question_type"] = q_type

    return parsed


def _demo_followups(question: dict, answer: str, max_followups: int = 2) -> list[str]:
    """Deterministic probing questions used in DEMO_MODE / on backend failure."""
    expected = question.get("expected_keywords", []) or []
    lowered = answer.lower()
    missing = [kw for kw in expected if kw.lower() not in lowered]

    questions: list[str] = []
    if missing:
        questions.append(f"You did not mention {missing[0]} — where does that fit into your answer?")
    if len(missing) > 1:
        questions.append(f"Can you give a concrete example that shows {missing[1]} in practice?")
    if not questions:
        questions.append("Can you give one concrete example from your own experience that backs that up?")
    return questions[:max_followups]


def generate_followups(
    question: dict,
    answer: str,
    history: list[dict] | None = None,
    role: str = "",
    max_followups: int = 2,
) -> list[str]:
    """Ask the agent for 1-2 probing follow-ups based on what the candidate said.

    Parameters
    ----------
    question      : The question dict that was answered.
    answer        : The candidate's answer text.
    history       : Multi-turn transcript so far ([{"role", "content"}, ...]).
    role          : Target role, for calibration.
    max_followups : Upper bound on returned questions (1 or 2).

    Returns
    -------
    List of 0..max_followups follow-up question strings.
    """
    answer = (answer or "").strip()
    if not answer:
        return []

    if is_demo_mode():
        return _demo_followups(question, answer, max_followups)

    messages = list(history or [])[-8:]
    messages.append({
        "role": "user",
        "content": (
            f"The question you asked was: {question.get('question', '')}\n\n"
            f"The candidate's answer was:\n{answer}\n\n"
            f"Write {max_followups} short probing follow-up questions that dig into the specific "
            "claims, gaps or vague parts of this answer. One or two sentences each, ending in a "
            "question mark. Do not restate the original question and do not introduce a new topic.\n\n"
            "Return ONLY a JSON array of strings, e.g. [\"Why did you choose X?\", \"How did you "
            "measure Y?\"]"
        ),
    })

    system_prompt = _FOLLOWUP_SYSTEM + (f" The target role is {role}." if role else "")
    text, _live = chat_messages(messages, system_prompt=system_prompt)
    if not text:
        logger.info("generate_followups: no agent response; using keyword fallback.")
        return _demo_followups(question, answer, max_followups)

    parsed = _parse_json_response(text)
    items: list[str] = []
    if isinstance(parsed, list):
        items = [str(x).strip() for x in parsed if isinstance(x, str) and str(x).strip()]
    if not items:
        # Last resort: keep any question-shaped lines from the raw response.
        items = [line.strip(" -•*\t0123456789.\"") for line in text.splitlines() if "?" in line]
        items = [i for i in items if i]
    if not items:
        return _demo_followups(question, answer, max_followups)

    logger.info("generate_followups: %d follow-ups.", len(items[:max_followups]))
    return items[:max_followups]


def answer_doubt(
    question: str,
    history: list[dict] | None = None,
    context: list[str] | None = None,
) -> str:
    """Answer an open-ended candidate question (the floating assistant).

    ``history`` is the prior chat ([{"role", "content"}, ...]) so the assistant
    keeps context; ``context`` is RAG-retrieved material for grounding.
    """
    question = (question or "").strip()
    if not question:
        return "Ask me anything about your interview preparation."

    context_block = "\n\n".join(context or [])
    if is_demo_mode():
        return (
            "**DEMO MODE** — the live agent is disabled, so this is a placeholder answer.\n\n"
            "In LIVE mode this question is sent to the watsonx Orchestrate agent together "
            "with the retrieved reference material from your knowledge base."
        )

    messages = list(history or [])[-6:]
    messages.append({
        "role": "user",
        "content": (
            (f"Reference material retrieved for this question:\n{context_block}\n\n" if context_block else "")
            + f"Question: {question}"
        ),
    })

    text, _live = chat_messages(messages, system_prompt=_STUDY_BUDDY_SYSTEM)
    if not text:
        return (
            "I could not reach the IBM watsonx Orchestrate agent just now. "
            "Check the mode badge in the sidebar and try again in a moment."
        )
    return text


def score_session(evaluations: list[dict]) -> dict:
    """
    Aggregate per-question evaluations into a session summary.

    Parameters
    ----------
    evaluations : List of evaluation dicts returned by evaluate_answer().

    Returns
    -------
    Dict with keys:
      overall_score   (float, mean of all scores),
      category_scores (dict mapping question type → mean score),
      verdict         (str: Excellent / Good / Needs Work / Insufficient),
      next_steps      (list[str] derived from improvement suggestions).
    """
    if not evaluations:
        return {
            "overall_score": 0.0,
            "category_scores": {},
            "verdict": "Insufficient",
            "next_steps": ["Complete at least one interview session to receive a roadmap."],
        }

    scores = [float(e.get("score", 0.0)) for e in evaluations]
    overall = round(mean(scores), 2)

    # Group scores by question type
    type_scores: dict[str, list[float]] = {}
    for ev in evaluations:
        q_type = ev.get("question_type", "unknown")
        type_scores.setdefault(q_type, []).append(float(ev.get("score", 0.0)))

    category_scores = {
        q_type: round(mean(vals), 2)
        for q_type, vals in type_scores.items()
    }

    # Determine verdict
    verdict = "Insufficient"
    for threshold, label in _VERDICT_MAP:
        if overall >= threshold:
            verdict = label
            break

    # Collect unique improvement suggestions as next steps
    seen: set[str] = set()
    next_steps: list[str] = []
    for ev in evaluations:
        for improvement in ev.get("improvements", []):
            if improvement and improvement not in seen:
                seen.add(improvement)
                next_steps.append(improvement)

    # Ensure there is at least one next step
    if not next_steps:
        if verdict == "Excellent":
            next_steps = ["Keep practising to maintain your performance."]
        else:
            next_steps = ["Review feedback for each question and revisit weaker areas."]

    return {
        "overall_score": overall,
        "category_scores": category_scores,
        "verdict": verdict,
        "next_steps": next_steps,
    }


def generate_roadmap(
    role: str,
    missing_skills: list[str],
    session_scores: dict,
    company: str = "",
    industry: str = "",
    experience_level: str = "",
) -> list[dict]:
    """
    Generate a personalised learning roadmap based on skill gaps and session performance.

    Parameters
    ----------
    role             : Target job role.
    missing_skills   : Skills absent from the candidate's resume.
    session_scores   : Dict returned by score_session().
    company          : Optional target company for tailored recommendations.
    industry         : Optional industry context.
    experience_level : Optional seniority for resource difficulty calibration.

    Returns
    -------
    List of roadmap task dicts with keys:
      task_title, resource_url, priority, estimated_days, topic.
    """
    if is_demo_mode():
        logger.info("DEMO_MODE: returning pre-canned roadmap.")
        return _DEMO_ROADMAP

    low_categories: list[str] = [
        q_type
        for q_type, score in session_scores.get("category_scores", {}).items()
        if score < 6.0
    ]
    priority_topics = list(dict.fromkeys(low_categories + missing_skills))
    if not priority_topics:
        priority_topics = missing_skills or [role + " fundamentals"]

    topics_str = ", ".join(priority_topics[:10])

    # Build enriched context
    context_lines = [f"Role: {role}"]
    if company:
        context_lines.append(f"Target Company: {company} — tailor at least one resource to their tech stack.")
    if industry:
        context_lines.append(f"Industry: {industry} — include industry-specific resources where relevant.")
    if experience_level:
        context_lines.append(
            f"Seniority: {experience_level} — choose resources appropriate for this level "
            "(beginner tutorials for Junior, advanced books/papers for Senior/Lead)."
        )
    context_header = "\n".join(context_lines)

    base_prompt = (
        f"You are a senior career coach building a targeted learning roadmap.\n"
        f"{context_header}\n"
        f"The candidate must improve in: {topics_str}.\n\n"
        "Generate a JSON array of 5 to 7 prioritised learning tasks. "
        "Return ONLY a valid JSON array — no markdown, no explanations. "
        "Each task must have exactly these fields:\n"
        '  "task_title"     (string — specific, actionable task description),\n'
        '  "resource_url"   (string — a real, publicly accessible URL: Coursera, YouTube, '
        "official documentation, GitHub, or IBM SkillsBuild),\n"
        '  "priority"       (string — one of: High, Medium, Low),\n'
        '  "estimated_days" (integer — realistic days to complete),\n'
        '  "topic"          (string — skill or area addressed).\n\n'
        "JSON array:"
    )

    response = generate_text(base_prompt)
    parsed = _parse_json_response(response)

    if not isinstance(parsed, list) or not parsed:
        logger.warning("generate_roadmap: invalid LLM response; using demo roadmap.")
        return _DEMO_ROADMAP

    required_roadmap_keys = {"task_title", "resource_url", "priority", "estimated_days", "topic"}
    valid_tasks = [t for t in parsed if isinstance(t, dict) and required_roadmap_keys.issubset(t.keys())]

    if not valid_tasks:
        return _DEMO_ROADMAP

    logger.info("generate_roadmap: %d tasks for role=%s company=%s.",
                len(valid_tasks), role, company or "—")
    return valid_tasks
