"""
src/analyzer.py
Resume & Job Role Analyzer for PrepWise AI.

Provides PDF text extraction, skill taxonomy matching, skills-gap analysis,
and job-description requirement extraction.  All LLM calls go through
watsonx_client.generate_text().  When DEMO_MODE=true the LLM functions
return realistic canned dicts without touching the network.
"""

import json
import logging
import re

from src.watsonx_client import generate_text, is_demo_mode

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Skill Taxonomy
# ---------------------------------------------------------------------------
SKILL_TAXONOMY: dict[str, list[str]] = {
    "Software Engineer": [
        "Python", "Java", "JavaScript", "TypeScript", "React", "Node.js",
        "SQL", "Git", "REST APIs", "Docker", "Kubernetes", "AWS",
        "System Design", "Data Structures", "Algorithms", "CI/CD",
        "Microservices",
    ],
    "Data Scientist": [
        "Python", "R", "Machine Learning", "Deep Learning", "TensorFlow",
        "PyTorch", "SQL", "Statistics", "Data Visualization", "Pandas",
        "NumPy", "Scikit-learn", "NLP", "Computer Vision",
        "Feature Engineering", "A/B Testing", "Tableau",
    ],
    "Product Manager": [
        "Product Strategy", "Roadmapping", "Agile", "Scrum", "User Research",
        "Data Analysis", "Stakeholder Management", "PRD Writing", "A/B Testing",
        "SQL", "JIRA", "Figma", "Go-to-Market", "OKRs", "Competitive Analysis",
    ],
    "Business Analyst": [
        "Requirements Gathering", "SQL", "Excel", "Power BI", "Tableau",
        "Process Modeling", "BPMN", "Stakeholder Management", "Data Analysis",
        "JIRA", "Agile", "Business Case Writing", "Gap Analysis", "UAT",
        "Visio",
    ],
    "DevOps Engineer": [
        "Docker", "Kubernetes", "Jenkins", "CI/CD", "Terraform", "Ansible",
        "AWS", "Azure", "GCP", "Linux", "Shell Scripting", "Monitoring",
        "Prometheus", "Grafana", "Git", "Python", "Infrastructure as Code",
    ],
}

# Flat set of all canonical skill strings for quick keyword matching
_ALL_SKILLS: list[str] = list(
    {skill for skills in SKILL_TAXONOMY.values() for skill in skills}
)


# ---------------------------------------------------------------------------
# PDF parsing
# ---------------------------------------------------------------------------

def parse_resume_pdf(uploaded_file) -> str:
    """
    Extract plain text from a Streamlit UploadedFile PDF using PyMuPDF.

    Args:
        uploaded_file: A Streamlit UploadedFile object (has a .read() method).

    Returns:
        Extracted text as a single string; empty string on failure.
    """
    try:
        import fitz  # PyMuPDF

        pdf_bytes = uploaded_file.read()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages: list[str] = []
        for page in doc:
            page_text = page.get_text()
            # Collapse multiple blank lines / excess whitespace
            page_text = re.sub(r"\n{3,}", "\n\n", page_text)
            page_text = re.sub(r"[ \t]+", " ", page_text)
            pages.append(page_text.strip())
        doc.close()
        return "\n\n".join(pages)
    except Exception as exc:  # noqa: BLE001
        logger.error("parse_resume_pdf failed: %s", exc, exc_info=True)
        return ""


# ---------------------------------------------------------------------------
# Skill extraction
# ---------------------------------------------------------------------------

def extract_skills(text: str) -> list[str]:
    """
    Extract skills from free text using two passes:

    1. Keyword match — case-insensitive scan of *text* against every skill in
       SKILL_TAXONOMY.  Returns the canonical casing of each matched skill.
    2. LLM pass — prompt the LLM to identify additional skills not already
       captured by the keyword pass.

    Returns a deduplicated, sorted list of skill strings.
    """
    if not text:
        return []

    # --- Pass 1: keyword matching -------------------------------------------
    found: set[str] = set()
    text_lower = text.lower()
    for skill in _ALL_SKILLS:
        # Use word-boundary regex so "R" doesn't match inside "React"
        pattern = r"(?<![A-Za-z0-9])" + re.escape(skill) + r"(?![A-Za-z0-9])"
        if re.search(pattern, text, re.IGNORECASE):
            found.add(skill)

    # --- Pass 2: LLM extraction --------------------------------------------
    already_found = ", ".join(sorted(found)) if found else "none"
    prompt = (
        "You are a resume parsing assistant. Extract additional professional "
        "skills from the text below that are NOT already in the provided list.\n\n"
        f"Already identified skills: {already_found}\n\n"
        "Resume / Job Description Text:\n"
        f"{text[:3000]}\n\n"
        "Return ONLY a JSON array of skill strings, e.g. [\"Skill A\", \"Skill B\"]. "
        "Return an empty array [] if no additional skills are found. "
        "Do NOT include any explanation."
    )

    try:
        raw = generate_text(prompt)
        # Extract first JSON array from the response
        match = re.search(r"\[.*?\]", raw, re.DOTALL)
        if match:
            extra_skills: list = json.loads(match.group())
            if isinstance(extra_skills, list):
                for skill in extra_skills:
                    if isinstance(skill, str) and skill.strip():
                        found.add(skill.strip())
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM skill extraction failed: %s", exc)

    return sorted(found)


# ---------------------------------------------------------------------------
# Skills-gap analysis
# ---------------------------------------------------------------------------

def analyze_gap(
    resume_text: str,
    target_role: str,
    jd_text: str = None,
    company: str = "",
    industry: str = "",
    experience_level: str = "",
) -> dict:
    """
    Compare extracted resume skills against the target role's taxonomy and
    optionally a job description, then return a structured gap analysis.

    Parameters
    ----------
    resume_text      : Raw text extracted from the candidate's resume.
    target_role      : Role key matching SKILL_TAXONOMY (e.g. "Software Engineer").
    jd_text          : Optional job description text to enrich gap detection.
    company          : Optional target company for context-aware recommendations.
    industry         : Optional industry for domain-specific advice.
    experience_level : Optional seniority level for calibrated gap framing.

    Returns
    -------
    {
        "present_skills":    list[str],
        "missing_skills":    list[str],
        "fit_score":         float (0–100),
        "summary":           str,
        "recommendations":   list[str],
        "cultural_fit_note": str  — company/industry-specific cultural fit observation
    }
    """
    if is_demo_mode():
        return {
            "present_skills": ["Python", "SQL", "Git", "REST APIs", "Agile"],
            "missing_skills": ["Kubernetes", "CI/CD", "System Design", "AWS"],
            "fit_score": 62.5,
            "summary": (
                "Your profile shows a solid foundation in core programming and "
                "version control. To strengthen your candidacy for this role, "
                "focus on cloud infrastructure skills and distributed systems design. "
                "Your Python proficiency is a strong asset that can be built upon."
            ),
            "recommendations": [
                "Complete an AWS or GCP cloud practitioner course.",
                "Build a CI/CD pipeline project using GitHub Actions or Jenkins.",
                "Study system design concepts via 'Designing Data-Intensive Applications'.",
                "Containerise a personal project with Docker and Kubernetes.",
            ],
            "cultural_fit_note": (
                f"{'For ' + company + ': e' if company else 'E'}mphasise collaboration, "
                "continuous learning, and ownership in your interview narratives."
            ),
        }

    # Identify present and missing skills relative to the role taxonomy
    role_skills: list[str] = SKILL_TAXONOMY.get(target_role, [])
    resume_skills: list[str] = extract_skills(resume_text)
    resume_skills_lower = {s.lower() for s in resume_skills}

    present_skills = [s for s in role_skills if s.lower() in resume_skills_lower]
    missing_skills = [s for s in role_skills if s.lower() not in resume_skills_lower]

    # Merge in any JD-required skills not already captured
    if jd_text:
        jd_requirements = extract_role_requirements(jd_text)
        for skill in jd_requirements.get("required_skills", []):
            if (
                skill.lower() not in resume_skills_lower
                and skill not in missing_skills
            ):
                missing_skills.append(skill)

    fit_score = (
        round(len(present_skills) / len(role_skills) * 100, 1)
        if role_skills else 0.0
    )

    # Build enriched prompt context
    context_lines = [f"Target role: {target_role}", f"Fit score: {fit_score}/100"]
    if company:
        context_lines.append(f"Target company: {company}")
    if industry:
        context_lines.append(f"Industry: {industry}")
    if experience_level:
        context_lines.append(f"Candidate level: {experience_level}")
    jd_context = f"\nJob Description:\n{jd_text[:1500]}" if jd_text else ""

    prompt = (
        "You are a senior career coach helping a candidate evaluate their readiness.\n"
        + "\n".join(context_lines)
        + f"\n\nPresent skills: {', '.join(present_skills) or 'none'}\n"
        f"Missing skills: {', '.join(missing_skills) or 'none'}\n"
        f"{jd_context}\n\n"
        "Return a JSON object with exactly these keys:\n"
        "  \"summary\": 2-3 sentence narrative assessment of the candidate's fit\n"
        "  \"recommendations\": array of 3-5 specific, actionable improvement steps\n"
        "  \"cultural_fit_note\": 1-2 sentence observation on cultural/industry fit "
        f"{'for ' + company if company else 'for the target company'}\n"
        "Return ONLY the JSON object, no extra text."
    )

    summary = (
        f"Fit score: {fit_score}/100. "
        f"You match {len(present_skills)} of {len(role_skills)} core skills for {target_role}."
    )
    recommendations: list[str] = []
    cultural_fit_note: str = ""

    try:
        raw = generate_text(prompt)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            summary = parsed.get("summary", summary)
            recommendations = parsed.get("recommendations", recommendations)
            cultural_fit_note = parsed.get("cultural_fit_note", "")
    except Exception as exc:  # noqa: BLE001
        logger.warning("analyze_gap LLM call failed: %s", exc)

    return {
        "present_skills": present_skills,
        "missing_skills": missing_skills,
        "fit_score": fit_score,
        "summary": summary,
        "recommendations": recommendations,
        "cultural_fit_note": cultural_fit_note,
    }


# ---------------------------------------------------------------------------
# Job Description requirement extraction
# ---------------------------------------------------------------------------

def extract_role_requirements(jd_text: str) -> dict:
    """
    Parse a job description for structured requirements using the LLM.

    Returns:
        {
            "required_skills":       list[str],
            "preferred_skills":      list[str],
            "experience_years":      int,
            "key_responsibilities":  list[str],
            "role_title":            str,
        }
    """
    if is_demo_mode():
        return {
            "required_skills": [
                "Python", "SQL", "System Design", "Docker", "Kubernetes",
            ],
            "preferred_skills": ["AWS", "Terraform", "Go"],
            "experience_years": 3,
            "key_responsibilities": [
                "Design and implement scalable backend services.",
                "Collaborate with cross-functional product and engineering teams.",
                "Write clean, well-tested, maintainable code.",
                "Participate in architectural discussions and code reviews.",
            ],
            "role_title": "Software Engineer",
        }

    prompt = (
        "You are a technical recruiter assistant. Parse the job description below "
        "and return a JSON object with exactly these keys:\n"
        "  \"role_title\": string — the job title\n"
        "  \"required_skills\": array of strings — must-have skills\n"
        "  \"preferred_skills\": array of strings — nice-to-have skills\n"
        "  \"experience_years\": integer — minimum years of experience required "
        "(0 if not stated)\n"
        "  \"key_responsibilities\": array of strings — 3–6 main duties\n\n"
        "Job Description:\n"
        f"{jd_text[:3000]}\n\n"
        "Return ONLY the JSON object, no extra text."
    )

    # Sensible default in case parsing fails
    defaults: dict = {
        "required_skills": [],
        "preferred_skills": [],
        "experience_years": 0,
        "key_responsibilities": [],
        "role_title": "Unknown",
    }

    try:
        raw = generate_text(prompt)
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            parsed = json.loads(match.group())
            # Coerce types defensively
            return {
                "role_title": str(parsed.get("role_title", defaults["role_title"])),
                "required_skills": list(parsed.get("required_skills", [])),
                "preferred_skills": list(parsed.get("preferred_skills", [])),
                "experience_years": int(parsed.get("experience_years", 0)),
                "key_responsibilities": list(parsed.get("key_responsibilities", [])),
            }
    except Exception as exc:  # noqa: BLE001
        logger.warning("extract_role_requirements LLM call failed: %s", exc)

    return defaults
