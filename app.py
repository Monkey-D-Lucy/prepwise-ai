"""
app.py — PrepWise AI Main Application
======================================
Streamlit entry point for the AICTE / IBM SkillsBuild 2026
Interview Trainer Agent (Problem Statement No. 22).

Run with:
    streamlit run app.py
"""

# ---------------------------------------------------------------------------
# Suppress TensorFlow / Keras imports inside `transformers` and
# `sentence_transformers` BEFORE any of those packages are imported.
# This avoids the Keras-3 / tf-keras conflict on machines that have
# TensorFlow installed alongside PyTorch.
# ---------------------------------------------------------------------------
import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

# ---------------------------------------------------------------------------
# MUST be the very first Streamlit call in the file
# ---------------------------------------------------------------------------
import streamlit as st

st.set_page_config(
    page_title="PrepWise AI",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Standard-library imports (safe before Streamlit widgets)
# ---------------------------------------------------------------------------
import json
import hashlib

# ---------------------------------------------------------------------------
# CSS Injection — load assets/style.css
# ---------------------------------------------------------------------------
_CSS_PATH = os.path.join(os.path.dirname(__file__), "assets", "style.css")


@st.cache_data(show_spinner=False)
def _load_css(path: str) -> str:
    """Read the stylesheet once per server instead of on every rerun."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read()
    except FileNotFoundError:
        return ""  # Graceful degradation if style.css is missing


_CSS = _load_css(_CSS_PATH)
if _CSS:
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Auto-initialization (runs once per server session)
# ---------------------------------------------------------------------------
@st.cache_resource
def initialize_app():
    """Initialize DB and RAG pipeline once per server lifetime."""
    from src.database import init_db
    from src.rag_engine import init_rag
    init_db()
    init_rag()
    return True


initialize_app()

# ---------------------------------------------------------------------------
# Lazy module imports (after init guard)
# ---------------------------------------------------------------------------
from src import database, analytics, guardrails, governance
from src.analyzer import SKILL_TAXONOMY, analyze_gap, extract_skills, parse_resume_pdf, extract_role_requirements
from src import interview_agent
from src.rag_engine import retrieve_context
from src import delivery as _delivery
from src import speech as _speech

# ---------------------------------------------------------------------------
# Session-state defaults
# ---------------------------------------------------------------------------
_SESSION_DEFAULTS: dict = {
    "current_user_id": None,
    "current_profile": {},
    "active_session": None,
    "questions": [],
    "answers": {},
    "evaluations": [],
    "interview_step": 0,   # 0=not started, 1=in progress, 2=complete
    "current_q_index": 0,
    "current_page": "🏠 Home",  # drives the sidebar nav router
    # --- Adaptive follow-ups / live voice interview / assistant ---
    "interview_mode": "written",      # "written" | "live"
    "interview_messages": [],         # multi-turn transcript sent to the agent
    "followups": {},                  # question index -> {items, answers, deliveries, done}
    "delivery_profiles": {},          # question index -> delivery.analyze() result
    "assistant_messages": [],         # floating assistant chat history
}

for _key, _val in _SESSION_DEFAULTS.items():
    if _key not in st.session_state:
        st.session_state[_key] = _val

# ---------------------------------------------------------------------------
# Login / Session restore
# ---------------------------------------------------------------------------
# Force redeploy marker: 2026-12-08
if st.session_state.current_user_id is None:
    # Try to restore from query param (email) for convenience
    _email_param = st.query_params.get("email")
    if _email_param:
        _user = database.get_user_by_email(_email_param)
        if _user:
            _profile = database.get_latest_user_with_profile()
            # Find the specific user's profile
            conn = database._connect()
            try:
                row = conn.execute(
                    """
                    SELECT u.*, p.resume_text, p.target_role, p.experience_years,
                           p.skills_json, p.updated_at as profile_updated_at
                    FROM users u
                    LEFT JOIN profiles p ON p.user_id = u.id
                    WHERE u.id = ?
                    """,
                    (_user["id"],),
                ).fetchone()
                if row:
                    data = database._row_to_dict(row)
                    skills = data.pop("skills_json", None)
                    if skills:
                        try:
                            data["skills"] = json.loads(skills)
                        except Exception:
                            data["skills"] = []
                    else:
                        data["skills"] = []
                    st.session_state.current_user_id = _user["id"]
                    st.session_state.current_profile = {
                        "name": data["name"],
                        "email": data["email"],
                        "target_role": data.get("target_role"),
                        "experience_years": data.get("experience_years", 0),
                        "resume_text": data.get("resume_text", ""),
                        "skills": data.get("skills", []),
                    }
            finally:
                conn.close()


# ---------------------------------------------------------------------------
# Deep link from the floating assistant button (?page=ask)
# ---------------------------------------------------------------------------
if st.query_params.get("page") == "ask":
    st.session_state["current_page"] = "🤖 Ask PrepWise"
    # Only remove the 'page' param, preserve email for session restore
    params = dict(st.query_params)
    params.pop("page", None)
    st.query_params.clear()
    st.query_params.update(params)


# ---------------------------------------------------------------------------
# Helper: score badge colour
# ---------------------------------------------------------------------------
def _score_badge_class(score: float) -> str:
    if score >= 7:
        return "pw-badge-green"
    elif score >= 4:
        return "pw-badge-amber"
    return "pw-badge-red"


@st.cache_data(ttl=300, show_spinner=False)
def _cached_performance_summary(user_id: int) -> dict:
    """Cache the KPI aggregate; cleared after a session is saved."""
    return analytics.get_performance_summary(user_id)


# ---------------------------------------------------------------------------
# Sidebar — custom nav built from st.button rows (styles in assets/style.css)
# ---------------------------------------------------------------------------
from src.watsonx_client import get_mode_label as _get_mode_label
from src.guardrails import DISCLAIMER_TEXT as _DISC

# Nav structure: (page_key, icon, label, section)
_NAV_ITEMS = [
    ("🏠 Home",                "🏠", "Home",                 "main"),
    ("👤 Profile Setup",       "👤", "Profile Setup",        "prepare"),
    ("📄 Resume Analyzer",     "📄", "Resume Analyzer",      "prepare"),
    ("🔍 Job Role Analyzer",   "🔍", "Job Role Analyzer",    "prepare"),
    ("📚 Question Bank",       "📚", "Question Bank",        "practice"),
    ("🎤 Mock Interview",      "🎤", "Mock Interview",       "practice"),
    ("📊 Evaluation Results",  "📊", "Evaluation Results",   "practice"),
    ("📈 Performance Dashboard","📈","Performance Dashboard", "insights"),
    ("🗺️ Learning Roadmap",    "🗺️", "Learning Roadmap",     "insights"),
    ("🔐 Governance & Audit",  "🔐", "Governance & Audit",   "insights"),
    ("🤖 Ask PrepWise",        "🤖", "Ask PrepWise",         "assistant"),
]
_PUBLIC_PAGES = {"👤 Profile Setup", "🔐 Login"}
_PAGES = [item[0] for item in _NAV_ITEMS]


def _set_page(page_key: str) -> None:
    """Nav callback — runs before the script body on the trigger run.

    Setting the page here (instead of after a button returns True) keeps the
    active highlight in sync with the page that is actually rendered.
    """
    st.session_state["current_page"] = page_key

_SECTION_LABELS = {
    "main":     None,          # no heading for home
    "prepare":  "PREPARE",
    "practice": "PRACTICE",
    "insights": "INSIGHTS",
    "assistant": "ASSISTANT",
}

with st.sidebar:
    # ── Header: brand + provider badge + mode pill ────────────────────
    # One HTML block on purpose: each separate st.markdown reserves its own
    # container height, and those boxes came out shorter than their content, so
    # the divider lines landed inside the following block.
    _mode_label, _mode_style = _get_mode_label()
    st.markdown(f"""
    <div class="pw-sidebar-head">
        <div class="pw-sidebar-logo-row">
            <span class="pw-sidebar-logo-icon">🎯</span>
            <div>
                <div class="pw-sidebar-logo-text">PrepWise AI</div>
                <div class="pw-sidebar-logo-sub">Interview Trainer Agent</div>
            </div>
        </div>
        <div class="pw-ibm-badge">
            <span>⚡</span>
            <span>Powered by <span>IBM watsonx Orchestrate</span></span>
        </div>
        <div class="pw-mode-pill" style="{_mode_style}">{_mode_label}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Nav items ──────────────────────────────────────────────────────
    _current = st.session_state["current_page"]
    _last_section = None
    
    # Build dynamic nav items based on auth state
    _nav_items = list(_NAV_ITEMS)
    if st.session_state.current_user_id is None:
        _nav_items.append(("🔐 Login", "🔐", "Login", "main"))
    
    for _page_key, _icon, _label, _section in _nav_items:
        # Emit section heading when section changes
        if _section != _last_section and _SECTION_LABELS[_section]:
            st.markdown(
                f'<span class="pw-nav-section">{_SECTION_LABELS[_section]}</span>',
                unsafe_allow_html=True,
            )
            _last_section = _section

        _is_active = (_page_key == _current)
        _btn_label = f"{_icon}  {_label}"
        # Every row is a button, so all rows share one height and label baseline.
        # The current page is disabled and styled as the active pill; the click is
        # handled by _set_page before the rerun body, which keeps the highlight in
        # step with the router at the bottom of this script (no st.rerun() needed).
        st.button(
            _btn_label,
            key=f"nav_{_page_key}",
            use_container_width=True,
            disabled=_is_active,
            on_click=_set_page,
            args=(_page_key,),
        )

    # ── Footer: profile strip + disclaimer + logout ────────────────────
    _profile = st.session_state.get("current_profile", {})
    _uname = _profile.get("name", "Guest") if _profile else "Guest"
    _urole = _profile.get("target_role", "No role set") if _profile else "No role set"
    _avatar_letter = (_uname[0].upper()) if _uname and _uname != "Guest" else "G"
    _disc_short = _DISC[:120] + "…"
    
    if st.session_state.current_user_id is not None:
        if st.button("🚪 Logout", key="sidebar_logout", use_container_width=True):
            # Clear session state
            for key in ["current_user_id", "current_profile", "active_session",
                        "questions", "answers", "evaluations", "interview_step",
                        "current_q_index", "interview_mode", "interview_messages",
                        "followups", "delivery_profiles", "assistant_messages"]:
                if key in st.session_state:
                    del st.session_state[key]
            # Re-initialize defaults
            for _key, _val in _SESSION_DEFAULTS.items():
                st.session_state[_key] = _val
            # Clear email query param
            st.query_params.clear()
            st.rerun()
    
    st.markdown(f"""
    <div class="pw-sidebar-foot">
        <div class="pw-sidebar-profile">
            <div class="pw-sidebar-avatar">{_avatar_letter}</div>
            <div>
                <p class="pw-sidebar-profile-name">{_uname}</p>
                <p class="pw-sidebar-profile-role">{_urole}</p>
            </div>
        </div>
        <div class="pw-sidebar-disclaimer">
            <p class="pw-sidebar-disclaimer__text">⚠️ {_disc_short}</p>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ===========================================================================
# PAGE FUNCTIONS
# ===========================================================================

# ---------------------------------------------------------------------------
# 1. Home
# ---------------------------------------------------------------------------
def show_home():
    st.markdown(
        """
        <div class="pw-header">
            <span class="pw-header__logo">🎯</span>
            <div>
                <p class="pw-header__title">PrepWise AI</p>
                <p class="pw-header__tagline">
                    AI-powered interview preparation · Grounded by IBM watsonx Orchestrate &amp; RAG
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uid = st.session_state.current_user_id or 0
    try:
        summary = _cached_performance_summary(uid)
    except Exception as exc:
        st.error(f"Could not load performance summary: {exc}")
        summary = {"total_sessions": 0, "avg_score": 0.0, "best_role": "—", "improvement_trend": "No data"}

    # KPI cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value">{summary["total_sessions"]}</span>'
            f'<span class="pw-metric__label">Total Sessions</span></div>',
            unsafe_allow_html=True,
        )
    with c2:
        avg = summary["avg_score"]
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value">{avg:.1f}</span>'
            f'<span class="pw-metric__label">Avg Score (/10)</span></div>',
            unsafe_allow_html=True,
        )
    with c3:
        best = summary["best_role"] or "—"
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value pw-metric__value--text">{best}</span>'
            f'<span class="pw-metric__label">Best Role</span></div>',
            unsafe_allow_html=True,
        )
    with c4:
        trend = summary["improvement_trend"]
        trend_icon = "📈" if trend == "Improving" else ("📉" if trend == "Declining" else "➡️")
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value pw-metric__value--icon">{trend_icon}</span>'
            f'<span class="pw-metric__label">{trend}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<hr class='pw-divider'>", unsafe_allow_html=True)

    if not st.session_state.current_user_id:
        st.markdown(
            """
            <div class="pw-alert pw-alert--info">
                👋 <strong>Welcome!</strong> Set up your profile to unlock personalised interview coaching.
                Use the sidebar navigation to get started.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Quick-start buttons — write directly to current_page and rerun
    qa, qb = st.columns(2)
    with qa:
        if st.button("🎤 Start Interview →", use_container_width=True):
            st.session_state["current_page"] = "🎤 Mock Interview"
            st.rerun()
    with qb:
        if st.button("👤 Setup Profile →", use_container_width=True):
            st.session_state["current_page"] = "👤 Profile Setup"
            st.rerun()

    # Feature overview cards
    st.markdown("### What PrepWise AI Can Do")
    fa, fb, fc = st.columns(3)
    with fa:
        st.markdown(
            '<div class="pw-card"><p class="pw-card__title">📄 Resume Analysis</p>'
            '<p class="pw-card__body">Upload your resume and get an instant skills-gap analysis '
            'with a fit score for your target role.</p></div>',
            unsafe_allow_html=True,
        )
    with fb:
        st.markdown(
            '<div class="pw-card"><p class="pw-card__title">🎤 Mock Interviews</p>'
            '<p class="pw-card__body">Practice with AI-generated, RAG-grounded questions '
            'and receive detailed per-answer feedback.</p></div>',
            unsafe_allow_html=True,
        )
    with fc:
        st.markdown(
            '<div class="pw-card"><p class="pw-card__title">🗺️ Learning Roadmap</p>'
            '<p class="pw-card__body">Get a personalised, priority-ordered study plan '
            'derived from your session performance and skill gaps.</p></div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# 2. Profile Setup
# ---------------------------------------------------------------------------
def show_profile_setup():
    st.title("👤 Profile Setup")

    col_form, col_display = st.columns([3, 2])

    with col_form:
        st.markdown("#### Your Details")
        with st.form("profile_form"):
            name = st.text_input("Full Name", value=st.session_state.current_profile.get("name", ""))
            email = st.text_input("Email Address", value=st.session_state.current_profile.get("email", ""))
            target_role = st.selectbox(
                "Target Role",
                options=list(SKILL_TAXONOMY.keys()),
                index=0,
            )
            experience = st.slider("Years of Experience", min_value=0, max_value=20, value=0)
            resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])
            submitted = st.form_submit_button("💾 Save Profile", use_container_width=True)

        if submitted:
            # Sanitize inputs (name only; email is stored as-is for user identity)
            try:
                name_clean, name_warns = guardrails.sanitize_input(name)
            except ValueError as exc:
                st.error(f"Input blocked: {exc}")
                return

            if name_warns:
                for w in name_warns:
                    st.warning(w)

            email_clean = email.strip().lower()
            if not name_clean.strip() or not email_clean:
                st.error("Name and email are required.")
                return

            try:
                user = database.upsert_user(name_clean.strip(), email_clean)
                profile = database.get_or_create_profile(user["id"])

                resume_text = ""
                skills = []
                if resume_file is not None:
                    with st.spinner("Parsing resume PDF…"):
                        resume_text = parse_resume_pdf(resume_file)
                    if resume_text:
                        with st.spinner("Extracting skills with AI…"):
                            try:
                                skills = extract_skills(resume_text)
                                governance.log_event(
                                    "skill_extraction",
                                    user["id"],
                                    resume_text[:200],
                                    str(skills),
                                )
                            except Exception as exc:
                                st.error(f"Skill extraction failed: {exc}")

                profile = database.update_profile(
                    user["id"],
                    resume_text=resume_text or None,
                    target_role=target_role,
                    experience_years=experience,
                    skills=skills or None,
                )

                # Update session state
                st.session_state.current_user_id = user["id"]
                st.session_state.current_profile = {
                    "name": name_clean.strip(),
                    "email": email_clean.strip(),
                    "target_role": target_role,
                    "experience_years": experience,
                    "resume_text": resume_text,
                    "skills": skills,
                    **profile,
                }

                # Persist email in query params so a reload restores the profile
                # without visiting Login again (the top-of-file restore block reads it)
                st.query_params["email"] = email_clean

                st.markdown(
                    '<div class="pw-alert pw-alert--success">✅ Profile saved successfully!</div>',
                    unsafe_allow_html=True,
                )
                # Re-run so the sidebar profile strip picks up the new
                # current_user_id / current_profile immediately instead of
                # still showing "Guest" until the next interaction.
                st.rerun()
            except Exception as exc:
                st.error(f"Failed to save profile: {exc}")

    with col_display:
        st.markdown("#### Current Profile")
        p = st.session_state.current_profile
        if p:
            st.markdown(
                f'<div class="pw-card">'
                f'<p class="pw-card__title">{p.get("name", "—")}</p>'
                f'<p class="pw-card__body">{p.get("email", "—")}</p>'
                f'<p class="pw-card__body">Role: <strong>{p.get("target_role", "—")}</strong></p>'
                f'<p class="pw-card__body">Experience: {p.get("experience_years", 0)} yrs</p>'
                f'</div>',
                unsafe_allow_html=True,
            )
            skills = p.get("skills") or []
            if isinstance(skills, str):
                try:
                    skills = json.loads(skills)
                except Exception:
                    skills = []
            if skills:
                badges = " ".join(
                    f'<span class="pw-badge pw-badge-blue">{s}</span>' for s in skills[:15]
                )
                st.markdown(f'<div class="pw-skill-cluster">{badges}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="pw-alert pw-alert--info">No profile saved yet. Fill in the form and save.</div>',
                unsafe_allow_html=True,
            )


# ---------------------------------------------------------------------------
# 3. Resume Analyzer
# ---------------------------------------------------------------------------
def show_resume_analyzer():
    st.title("📄 Resume Analyzer")

    p = st.session_state.current_profile
    if not p or not p.get("resume_text"):
        st.warning("No resume found. Please upload a resume in **Profile Setup** first.")
        return

    resume_text = p.get("resume_text", "")
    target_role = p.get("target_role", list(SKILL_TAXONOMY.keys())[0])

    with st.expander("📋 Resume Text Preview", expanded=False):
        st.text(resume_text[:2000] + ("…" if len(resume_text) > 2000 else ""))

    if st.button("🔍 Run Gap Analysis", use_container_width=False):
        with st.spinner("Analysing resume against role requirements…"):
            try:
                clean_text, warns = guardrails.sanitize_input(resume_text)
                for w in warns:
                    st.warning(w)
                result = analyze_gap(clean_text, target_role)
                governance.log_event(
                    "resume_analysis",
                    st.session_state.current_user_id or 0,
                    clean_text[:200],
                    str(result.get("fit_score", "")),
                )
                st.session_state["_gap_result"] = result
            except ValueError as exc:
                st.error(f"Input blocked: {exc}")
                return
            except Exception as exc:
                st.error(f"Gap analysis failed: {exc}")
                return

    result = st.session_state.get("_gap_result")
    if not result:
        st.info("Click **Run Gap Analysis** to analyse your resume.")
        return

    # Fit score
    score = result.get("fit_score", 0)
    score_cls = _score_badge_class(score / 10)
    st.markdown(
        f'<div class="pw-metric" style="max-width:200px;">'
        f'<span class="pw-metric__value" style="color:var(--pw-{"green" if score>=70 else "amber" if score>=40 else "red"});">{score:.0f}%</span>'
        f'<span class="pw-metric__label">Role Fit Score</span></div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**✅ Present Skills**")
        present = result.get("present_skills", [])
        if present:
            badges = " ".join(f'<span class="pw-badge pw-badge-green">{s}</span>' for s in present)
            st.markdown(f'<div class="pw-skill-cluster">{badges}</div>', unsafe_allow_html=True)
        else:
            st.caption("None detected.")

    with col_b:
        st.markdown("**❌ Missing Skills**")
        missing = result.get("missing_skills", [])
        if missing:
            badges = " ".join(f'<span class="pw-badge pw-badge-red">{s}</span>' for s in missing)
            st.markdown(f'<div class="pw-skill-cluster">{badges}</div>', unsafe_allow_html=True)
        else:
            st.caption("None — great fit!")

    # Summary card
    summary = result.get("summary", "")
    if summary:
        st.markdown(
            f'<div class="pw-card"><p class="pw-card__title">📝 Gap Analysis Summary</p>'
            f'<p class="pw-card__body">{summary}</p></div>',
            unsafe_allow_html=True,
        )

    # Recommendations
    recs = result.get("recommendations", [])
    if recs:
        st.markdown("**💡 Recommendations**")
        for i, rec in enumerate(recs, 1):
            st.markdown(f"{i}. {rec}")


# ---------------------------------------------------------------------------
# 4. Job Role Analyzer
# ---------------------------------------------------------------------------
def show_job_role_analyzer():
    st.title("🔍 Job Role Analyzer")
    st.markdown("Paste a job description to extract requirements and compare with your profile.")

    jd_text = st.text_area("Job Description", height=250, placeholder="Paste the full job description here…")

    if st.button("🔍 Analyze Job Description", use_container_width=False):
        if not jd_text.strip():
            st.warning("Please paste a job description first.")
            return
        try:
            clean_jd, warns = guardrails.sanitize_input(jd_text)
            for w in warns:
                st.warning(w)
        except ValueError as exc:
            st.error(f"Input blocked: {exc}")
            return

        with st.spinner("Extracting role requirements with AI…"):
            try:
                reqs = extract_role_requirements(clean_jd)
                governance.log_event(
                    "jd_analysis",
                    st.session_state.current_user_id or 0,
                    clean_jd[:200],
                    str(reqs.get("role_title", "")),
                )
                st.session_state["_jd_reqs"] = reqs
            except Exception as exc:
                st.error(f"JD analysis failed: {exc}")
                return

    reqs = st.session_state.get("_jd_reqs")
    if not reqs:
        return

    st.markdown(f"### Role: **{reqs.get('role_title', 'Unknown')}**")
    st.caption(f"Minimum experience: {reqs.get('experience_years', 0)} year(s)")

    col_r, col_p = st.columns(2)
    with col_r:
        st.markdown("**Required Skills**")
        req_skills = reqs.get("required_skills", [])
        if req_skills:
            badges = " ".join(f'<span class="pw-badge pw-badge-red">{s}</span>' for s in req_skills)
            st.markdown(f'<div class="pw-skill-cluster">{badges}</div>', unsafe_allow_html=True)
    with col_p:
        st.markdown("**Preferred Skills**")
        pref_skills = reqs.get("preferred_skills", [])
        if pref_skills:
            badges = " ".join(f'<span class="pw-badge pw-badge-amber">{s}</span>' for s in pref_skills)
            st.markdown(f'<div class="pw-skill-cluster">{badges}</div>', unsafe_allow_html=True)

    responsibilities = reqs.get("key_responsibilities", [])
    if responsibilities:
        st.markdown("**Key Responsibilities**")
        for r in responsibilities:
            st.markdown(f"- {r}")

    # Alignment matrix vs profile
    p = st.session_state.current_profile
    profile_skills_raw = p.get("skills", []) if p else []
    if isinstance(profile_skills_raw, str):
        try:
            profile_skills_raw = json.loads(profile_skills_raw)
        except Exception:
            profile_skills_raw = []
    profile_skills_lower = {s.lower() for s in (profile_skills_raw or [])}

    if profile_skills_lower and req_skills:
        st.markdown("**Alignment Matrix — Your Profile vs JD**")
        matched = [s for s in req_skills if s.lower() in profile_skills_lower]
        unmatched = [s for s in req_skills if s.lower() not in profile_skills_lower]
        col_m, col_u = st.columns(2)
        with col_m:
            st.markdown("✅ You have:")
            for s in matched:
                st.markdown(f"&nbsp;&nbsp;• {s}")
        with col_u:
            st.markdown("❌ You're missing:")
            for s in unmatched:
                st.markdown(f"&nbsp;&nbsp;• {s}")


# ---------------------------------------------------------------------------
# 5. Question Bank
# ---------------------------------------------------------------------------
def show_question_bank():
    st.title("📚 Question Bank")
    st.markdown("Search the RAG-indexed interview Q&A corpus.")

    col_s, col_r = st.columns([3, 1])
    with col_s:
        query = st.text_input("Search questions…", placeholder="e.g. system design, STAR method, Python")
    with col_r:
        role_filter = st.selectbox("Filter by Role", ["All"] + list(SKILL_TAXONOMY.keys()))

    if query.strip():
        try:
            clean_q, warns = guardrails.sanitize_input(query)
            for w in warns:
                st.warning(w)
        except ValueError as exc:
            st.error(f"Input blocked: {exc}")
            return

        with st.spinner("Retrieving relevant questions…"):
            try:
                role_arg = None if role_filter == "All" else role_filter
                results = retrieve_context(clean_q, role=role_arg, top_k=10)
            except Exception as exc:
                st.error(f"Retrieval failed: {exc}")
                return

        if not results:
            st.markdown(
                '<div class="pw-alert pw-alert--warning">No results found. Try a different query.</div>',
                unsafe_allow_html=True,
            )
            return

        st.markdown(f"**{len(results)} result(s) found**")
        for i, chunk in enumerate(results, 1):
            lines = chunk.split("\n")
            q_line = next((l for l in lines if l.startswith("Q:")), "")
            a_line = next((l for l in lines if l.startswith("A:")), "")
            meta_line = next((l for l in lines if l.startswith("Role:")), "")

            role_part = ""
            topic_part = ""
            diff_part = ""
            if meta_line:
                parts = meta_line.replace("Role:", "").split("|")
                role_part = parts[0].strip() if len(parts) > 0 else ""
                topic_part = parts[1].replace("Topic:", "").strip() if len(parts) > 1 else ""
                diff_part = parts[2].replace("Difficulty:", "").strip() if len(parts) > 2 else ""

            role_badge = f'<span class="pw-badge pw-badge-blue">{role_part}</span>' if role_part else ""
            topic_badge = f'<span class="pw-badge pw-badge-gray">{topic_part}</span>' if topic_part else ""
            diff_badge_cls = "pw-badge-green" if diff_part == "Easy" else ("pw-badge-amber" if diff_part == "Medium" else "pw-badge-red")
            diff_badge = f'<span class="pw-badge {diff_badge_cls}">{diff_part}</span>' if diff_part else ""

            st.markdown(
                f'<div class="pw-card">'
                f'<p class="pw-card__title">{q_line.replace("Q: ", "", 1)}</p>'
                f'<p class="pw-card__body">{a_line.replace("A: ", "<em>", 1)}</em></p>'
                f'<div style="margin-top:0.5rem;">{role_badge} {topic_badge} {diff_badge}'
                f'<span class="pw-citation">[{i}]</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="pw-alert pw-alert--info">Enter a search term above to explore the question bank.</div>',
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Interview helpers — voice, adaptive follow-ups, evaluation
# ---------------------------------------------------------------------------
def _speak_question(text: str) -> None:
    """Read *text* aloud in the browser (Web Speech API — no audio files)."""
    if not text:
        return
    try:
        import streamlit.components.v1 as _components

        _components.html(
            "<script>"
            f"const u = new SpeechSynthesisUtterance({json.dumps(text)});"
            "u.lang = 'en-IN'; u.rate = 0.98;"
            "window.speechSynthesis.cancel();"
            "window.speechSynthesis.speak(u);"
            "</script>",
            height=0,
        )
    except Exception:
        pass  # TTS is a nicety; never block the interview on it


def _flush_interview_state() -> None:
    """Drop the transcript and every per-question widget value from a previous run.

    Widget keys survive an interview restart, so without this the next session opens
    with the old answers and recordings already filled in.
    """
    for key in list(st.session_state.keys()):
        if key.startswith(("answer_", "audio_", "fup_ans_", "fup_audio_", "fup_go_", "submit_",
                           "transcribe_", "show_typed_")):
            del st.session_state[key]
    st.session_state.interview_messages = []
    st.session_state.followups = {}
    st.session_state.delivery_profiles = {}
    st.session_state["_spoken_q"] = None


def _render_typed_answer(idx: int, is_last: bool) -> None:
    """Typed answer box — written mode, and the live-mode fallback when the mic fails."""
    st.text_area(
        "Your Answer",
        key=f"answer_{idx}",
        height=180,
        placeholder="Type your answer here…",
    )
    label = "✅ Submit & Evaluate" if is_last else "➡️ Next Question"
    if st.button(label, key=f"submit_{idx}", use_container_width=False):
        _commit_answer(idx, st.session_state.get(f"answer_{idx}", ""), None)


def _commit_answer(idx: int, text: str, audio_bytes) -> None:
    """Store an answer (with delivery metrics when spoken) and fetch follow-ups."""
    raw = (text or "").strip()
    if not raw:
        st.warning("Please provide an answer before continuing.")
        return

    try:
        clean_ans, warns = guardrails.sanitize_input(raw)
        for w in warns:
            st.warning(w)
    except ValueError as exc:
        st.error(f"Input blocked: {exc}")
        return

    # Clear the "type instead" flag since we're committing an answer
    st.session_state.pop(f"show_typed_{idx}", None)

    st.session_state.answers[idx] = clean_ans
    if audio_bytes:
        try:
            st.session_state.delivery_profiles[idx] = _delivery.analyze(clean_ans, audio_bytes=audio_bytes)
        except Exception as exc:  # noqa: BLE001
            st.session_state.delivery_profiles.pop(idx, None)
            st.caption(f"Delivery metrics unavailable: {exc}")
    else:
        st.session_state.delivery_profiles.pop(idx, None)

    question = st.session_state.questions[idx]
    with st.spinner("Your interviewer is thinking about a follow-up…"):
        try:
            items = interview_agent.generate_followups(
                question,
                clean_ans,
                history=st.session_state.interview_messages,
                role=st.session_state.get("_interview_role", ""),
            )
        except Exception as exc:  # noqa: BLE001
            items = []
            st.caption(f"Follow-up generation skipped: {exc}")

    st.session_state.interview_messages.append(
        {"role": "assistant", "content": f"Question: {question.get('question', '')}"}
    )
    st.session_state.interview_messages.append({"role": "user", "content": clean_ans})

    if not items:
        _advance_question(idx)  # nothing to probe — move on without a dead stage
        return

    st.session_state.followups[idx] = {"items": items, "answers": [""] * len(items)}
    st.rerun()


def _evaluate_all() -> None:
    """Score every answer, folding in the follow-up exchanges and delivery data."""
    questions = st.session_state.questions
    evaluations = []
    with st.spinner("Evaluating your answers with AI…"):
        try:
            for i, q_item in enumerate(questions):
                ans = st.session_state.answers.get(i, "")
                context = retrieve_context(q_item.get("question", ""), top_k=3)
                fup = st.session_state.followups.get(i, {})
                fup_deliveries = fup.get("deliveries") or []
                pairs = [
                    {
                        "question": fq,
                        "answer": fa,
                        "delivery": fup_deliveries[j] if j < len(fup_deliveries) else None,
                    }
                    for j, (fq, fa) in enumerate(zip(fup.get("items", []), fup.get("answers", [])))
                ]
                ev = interview_agent.evaluate_answer(q_item, ans, context, followups=pairs)
                ev["question_text"] = q_item.get("question", "")
                ev["followups"] = pairs
                ev["delivery"] = st.session_state.delivery_profiles.get(i)
                evaluations.append(ev)
            governance.log_event(
                "evaluation_complete",
                st.session_state.current_user_id or 0,
                str(len(evaluations)) + " answers",
                str([e.get("score") for e in evaluations]),
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Evaluation failed: {exc}")
            return

    st.session_state.evaluations = evaluations
    st.session_state.interview_step = 2
    st.rerun()


def _advance_question(idx: int) -> None:
    """Mark this question finished, then move on or evaluate the whole session."""
    finished = st.session_state.followups.get(idx)
    if finished:
        finished["done"] = True
    if idx >= len(st.session_state.questions) - 1:
        _evaluate_all()
    else:
        st.session_state.current_q_index = idx + 1
        st.rerun()


# ---------------------------------------------------------------------------
# 6. Mock Interview
# ---------------------------------------------------------------------------
def show_mock_interview():
    st.title("🎤 Mock Interview")

    step = st.session_state.interview_step

    # ---- Step 0: Setup ----
    if step == 0:
        st.markdown("Configure your interview session below.")
        with st.form("interview_setup_form"):
            role = st.selectbox("Target Role", list(SKILL_TAXONOMY.keys()))
            difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
            num_q = st.slider("Number of Questions", min_value=3, max_value=10, value=7)
            mode_choice = st.radio(
                "Interview Mode",
                ["📝 Written — type your answers", "🎙️ Live — speak your answers"],
                horizontal=True,
                help=(
                    "Written: read the question and type. Live: the question is read aloud, "
                    "you answer out loud, and your delivery (pace, fillers, pauses) is measured."
                ),
            )
            read_aloud = st.checkbox("🔊 Read questions aloud", value=True)
            start = st.form_submit_button("🚀 Start Interview", use_container_width=True)

        if start:
            p = st.session_state.current_profile
            skills = p.get("skills", []) if p else []
            if isinstance(skills, str):
                try:
                    skills = json.loads(skills)
                except Exception:
                    skills = []

            with st.spinner("Generating questions with IBM watsonx.ai…"):
                try:
                    questions = interview_agent.generate_questions(role, difficulty, skills or [], num_q)
                    governance.log_event(
                        "question_generation",
                        st.session_state.current_user_id or 0,
                        f"{role} {difficulty} {num_q}q",
                        f"{len(questions)} questions generated",
                    )
                except Exception as exc:
                    st.error(f"Question generation failed: {exc}")
                    return

            st.session_state.questions = questions
            st.session_state.answers = {}
            st.session_state.evaluations = []
            st.session_state.current_q_index = 0
            st.session_state.interview_step = 1
            st.session_state["_interview_role"] = role
            st.session_state["_interview_difficulty"] = difficulty
            st.session_state.interview_mode = "live" if mode_choice.startswith("🎙️") else "written"
            st.session_state["_read_aloud"] = read_aloud
            _flush_interview_state()
            st.rerun()

    # ---- Step 1: In Progress ----
    elif step == 1:
        questions = st.session_state.questions
        idx = st.session_state.current_q_index
        total = len(questions)

        if not questions or idx >= total:
            st.warning("No questions available. Please restart the interview.")
            if st.button("🔄 Restart"):
                st.session_state.interview_step = 0
                st.rerun()
            return

        # Progress bar
        progress = idx / total
        st.progress(progress, text=f"Question {idx + 1} of {total}")

        q = questions[idx]
        q_type = q.get("type", "unknown")
        type_badge_cls = {
            "technical": "pw-badge-blue",
            "behavioral": "pw-badge-green",
            "situational": "pw-badge-amber",
            "role_specific": "pw-badge-red",
        }.get(q_type, "pw-badge-gray")

        st.markdown(
            f'<div class="pw-card">'
            f'<div style="margin-bottom:0.5rem;">'
            f'<span class="pw-badge pw-badge-gray">Q{idx + 1}</span> '
            f'<span class="pw-badge {type_badge_cls}">{q_type.replace("_", " ").title()}</span>'
            f'</div>'
            f'<p class="pw-card__title" style="font-size:1.1rem;">{q.get("question", "")}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

        with st.expander("💡 Hint", expanded=False):
            st.markdown(q.get("hint", "No hint available."))

        # Both sides of the conversation: what the interviewer asked and what you said
        if st.session_state.interview_messages:
            with st.expander("📜 Conversation transcript"):
                for _turn in st.session_state.interview_messages:
                    _content = str(_turn.get("content", ""))
                    _is_agent = _turn.get("role") == "assistant"
                    _shown = _content
                    for _prefix in ("Question: ", "Follow-up: "):
                        if _shown.startswith(_prefix):
                            _shown = _shown[len(_prefix):]
                    st.markdown(f"**{'🎯 Interviewer' if _is_agent else '🧑‍🎓 You'}:** {_shown}")

        live_mode = st.session_state.get("interview_mode") == "live"
        is_last = (idx == total - 1)

        # Live mode: read the question aloud once per question index
        if (
            live_mode
            and st.session_state.get("_read_aloud", True)
            and st.session_state.get("_spoken_q") != idx
        ):
            _speak_question(q.get("question", ""))
            st.session_state["_spoken_q"] = idx

        # Stage derives from the stored follow-ups: no extra flag can go stale
        fups = st.session_state.followups.get(idx, {})
        items = fups.get("items") or []
        awaiting_followups = bool(items) and not fups.get("done")

        # Already finished this question (e.g. the last question whose follow-ups
        # are complete) but still on step 1: finish the session instead of
        # re-showing the answer box, which would let the user re-submit and loop.
        if fups.get("done") and is_last:
            _evaluate_all()
            return

        # Show typed answer box if user chose to type (persisted via session state)
        show_typed = st.session_state.get(f"show_typed_{idx}", False)

        if not awaiting_followups:
            if live_mode and not show_typed:
                st.markdown(
                    '<div class="pw-live-pill">🎙️ <strong>Live mode</strong> — the question was read aloud. '
                    f"Record your answer; it will be transcribed when you stop recording.<br>"
                    f"<span style=\"opacity:0.75;\">Transcription: {_speech.engine_status()}</span></div>",
                    unsafe_allow_html=True,
                )
                recording = st.audio_input("Record your answer", key=f"audio_{idx}")
                if recording is not None:
                    _audio_bytes = recording.getvalue()
                    _recording_id = hashlib.sha256(_audio_bytes).hexdigest()
                    _attempt_key = f"_transcribed_recording_{idx}"
                    if st.session_state.get(_attempt_key) != _recording_id:
                        # Streamlit reruns after the recording completes. Process each
                        # clip once so unrelated reruns do not resubmit the answer.
                        st.session_state[_attempt_key] = _recording_id
                        with st.spinner("Transcribing your recording…"):
                            _text, _note = _speech.transcribe(_audio_bytes)
                        if _text.strip():
                            _commit_answer(idx, _text, _audio_bytes)
                            st.toast("✅ Answer submitted", icon="✅")
                        else:
                            st.error(f"Could not transcribe ({_note}). Record again or type your answer instead.")
                if st.button("⌨️ Type instead", key=f"type_instead_{idx}", use_container_width=True):
                    st.session_state[f"show_typed_{idx}"] = True
                    st.rerun()
            else:
                # Written mode, or live mode with "Type instead" clicked
                _render_typed_answer(idx, is_last)
        else:
            st.markdown(
                '<div class="pw-followup">'
                '<p class="pw-followup__label">🤔 Your interviewer wants to dig deeper</p>'
                '<p class="pw-followup__hint">These follow-ups come from what you actually said.</p>'
                "</div>",
                unsafe_allow_html=True,
            )
            for j, fq in enumerate(items):
                st.markdown(
                    f'<div class="pw-followup"><p class="pw-followup__q">{j + 1}. {fq}</p></div>',
                    unsafe_allow_html=True,
                )
                if live_mode:
                    _rec = st.audio_input(f"Answer follow-up {j + 1}", key=f"fup_audio_{idx}_{j}")
                    if _rec is not None:
                        _audio_bytes = _rec.getvalue()
                        _rec_id = hashlib.sha256(_audio_bytes).hexdigest()
                        _attempt_key = f"_fup_transcribed_rec_{idx}_{j}"
                        if st.session_state.get(_attempt_key) != _rec_id:
                            st.session_state[_attempt_key] = _rec_id
                            with st.spinner(f"Transcribing follow-up {j + 1}…"):
                                _text, _note = _speech.transcribe(_audio_bytes)
                            if _text.strip():
                                # Store transcribed text in the text area
                                st.session_state[f"fup_ans_{idx}_{j}"] = _text.strip()
                                st.session_state[f"fup_delivery_{idx}_{j}"] = _delivery.analyze(
                                    _text.strip(), audio_bytes=_audio_bytes
                                )
                                st.toast(f"✅ Follow-up {j + 1} transcribed", icon="✅")
                                st.rerun()
                            else:
                                st.error(f"Could not transcribe ({_note}). Record again or type your answer.")
                    st.text_area("Or type your answer", key=f"fup_ans_{idx}_{j}", height=110)
                else:
                    st.text_area(
                        f"Your answer to follow-up {j + 1}",
                        key=f"fup_ans_{idx}_{j}",
                        height=110,
                    )

            # Auto-advance if all follow-ups have answers (transcribed or typed)
            _all_answered = all(
                st.session_state.get(f"fup_ans_{idx}_{j}", "").strip()
                for j in range(len(items))
            )
            if _all_answered:
                # Persist transcribed/typed follow-up answers (and any live-mode
                # delivery profiles) before advancing, so evaluation can read them.
                followup_answers: list[str] = []
                followup_deliveries: list[dict | None] = []
                for j in range(len(items)):
                    raw = st.session_state.get(f"fup_ans_{idx}_{j}", "").strip()
                    followup_answers.append(
                        guardrails.sanitize_input(raw)[0] if raw else ""
                    )
                    followup_deliveries.append(st.session_state.get(f"fup_delivery_{idx}_{j}"))
                fups["answers"] = followup_answers
                fups["deliveries"] = followup_deliveries
                # Small delay to let toast show, then advance
                _advance_question(idx)
                return

            if st.button("➡️ Continue", key=f"fup_go_{idx}", use_container_width=False):
                followup_answers: list[str] = []
                followup_deliveries: list[dict | None] = []
                try:
                    for j in range(len(items)):
                        raw = ""
                        profile = None
                        if live_mode:
                            _rec = st.session_state.get(f"fup_audio_{idx}_{j}")
                            if _rec is not None:
                                _audio = _rec.getvalue()
                                with st.spinner(f"Transcribing follow-up {j + 1}…"):
                                    raw, _note = _speech.transcribe(_audio)
                                if raw.strip():
                                    profile = _delivery.analyze(raw, audio_bytes=_audio)
                            # No recording, or nothing intelligible: accept typed text
                            raw = raw or st.session_state.get(f"fup_ans_{idx}_{j}", "")
                        else:
                            raw = st.session_state.get(f"fup_ans_{idx}_{j}", "")
                        raw = raw.strip()
                        followup_answers.append(guardrails.sanitize_input(raw)[0] if raw else "")
                        followup_deliveries.append(profile)
                except ValueError as exc:
                    st.error(f"Input blocked: {exc}")
                    return

                fups["answers"] = followup_answers
                fups["deliveries"] = followup_deliveries
                for fq, fa in zip(items, followup_answers):
                    st.session_state.interview_messages.append(
                        {"role": "assistant", "content": f"Follow-up: {fq}"}
                    )
                    st.session_state.interview_messages.append(
                        {"role": "user", "content": fa or "(no answer)"}
                    )
                _advance_question(idx)

    # ---- Step 2: Complete ----
    elif step == 2:
        st.markdown(
            '<div class="pw-alert pw-alert--success">🎉 <strong>Interview Complete!</strong> '
            'Your answers have been evaluated.</div>',
            unsafe_allow_html=True,
        )
        if st.button("📊 View Results →", use_container_width=False):
            st.session_state["current_page"] = "📊 Evaluation Results"
            st.rerun()
        if st.button("🔄 Start New Interview", use_container_width=False):
            st.session_state.interview_step = 0
            _flush_interview_state()
            st.rerun()


# ---------------------------------------------------------------------------
# 7. Evaluation Results
# ---------------------------------------------------------------------------
def show_evaluation_results():
    st.title("📊 Evaluation Results")

    evaluations = st.session_state.evaluations
    if not evaluations:
        st.info("No evaluation results yet. Complete a **Mock Interview** first.")
        return

    session_summary = interview_agent.score_session(evaluations)
    overall = session_summary.get("overall_score", 0.0)
    verdict = session_summary.get("verdict", "—")
    category_scores = session_summary.get("category_scores", {})
    next_steps = session_summary.get("next_steps", [])

    # Overall score badge
    badge_cls = _score_badge_class(overall)
    badge_color = {"pw-badge-green": "#22C55E", "pw-badge-amber": "#F59E0B", "pw-badge-red": "#EF4444"}.get(badge_cls, "#0F62FE")
    st.markdown(
        f'<div style="text-align:center;margin-bottom:1.5rem;">'
        f'<span style="font-size:3.5rem;font-weight:700;color:{badge_color};">{overall:.1f}</span>'
        f'<span style="display:block;font-size:1rem;color:#94A3B8;">/ 10 — {verdict}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Radar chart
    if category_scores:
        try:
            fig = analytics.plot_category_radar(category_scores)
            st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not render radar chart: {exc}")

    # Per-question scorecard table
    st.markdown("#### Scorecard")
    rows_html = ""
    for i, ev in enumerate(evaluations, 1):
        sc = ev.get("score", 0)
        sc_cls = "pw-scorecard__score--high" if sc >= 7 else ("pw-scorecard__score--mid" if sc >= 4 else "pw-scorecard__score--low")
        kw_count = len(ev.get("keywords_hit", []))
        q_type = ev.get("question_type", "—").replace("_", " ").title()
        rows_html += (
            f"<tr><td>{i}</td><td>{q_type}</td>"
            f'<td class="{sc_cls}">{sc:.1f}</td>'
            f"<td>{kw_count}</td></tr>"
        )

    st.markdown(
        f'<table class="pw-scorecard">'
        f'<thead><tr><th>Q#</th><th>Type</th><th>Score</th><th>Keywords Hit</th></tr></thead>'
        f"<tbody>{rows_html}</tbody></table>",
        unsafe_allow_html=True,
    )

    # Delivery summary across the session (spoken answers and follow-ups)
    _profiles = [e.get("delivery") for e in evaluations if e.get("delivery")]
    _profiles += [
        _pair.get("delivery")
        for _ev in evaluations
        for _pair in (_ev.get("followups") or [])
        if _pair.get("delivery")
    ]
    if _profiles:
        _wpms = [p.get("wpm", 0) for p in _profiles if p.get("wpm")]
        _avg_wpm = int(sum(_wpms) / len(_wpms)) if _wpms else 0
        _fillers = sum(p.get("filler_total", 0) for p in _profiles)
        _pauses = sum(p.get("pause_count", 0) for p in _profiles)
        st.markdown("#### 🎙️ Delivery Across the Session")
        st.markdown(
            f"- **Average pace:** {_avg_wpm} wpm"
            f"\n- **Filler words:** {_fillers} across {len(_profiles)} spoken answer(s)"
            f"\n- **Long pauses (≥0.7s):** {_pauses}"
        )

    # Per-question expandable feedback
    st.markdown("#### Detailed Feedback")
    for i, ev in enumerate(evaluations, 1):
        q_text = ev.get("question_text", f"Question {i}")
        with st.expander(f"Q{i}: {q_text[:80]}…" if len(q_text) > 80 else f"Q{i}: {q_text}"):
            st.markdown(f"**Feedback:** {ev.get('feedback', '—')}")
            strengths = ev.get("strengths", [])
            improvements = ev.get("improvements", [])
            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("**Strengths ✅**")
                for s in strengths:
                    st.markdown(f"- {s}")
            with sc2:
                st.markdown("**Areas to Improve 🔧**")
                for s in improvements:
                    st.markdown(f"- {s}")

            _delivery_profile = ev.get("delivery")
            if _delivery_profile:
                _band = _delivery_profile.get("band", "")
                _band_cls = "pw-delivery__band" if _band == "Confident" else "pw-delivery__band pw-delivery__band--warn"
                st.markdown("**🎙️ Delivery**")
                st.markdown(
                    f'<div class="pw-delivery">'
                    f'<span class="pw-delivery__item"><strong>{_delivery_profile.get("wpm") or "—"}</strong> wpm</span>'
                    f'<span class="pw-delivery__item"><strong>{_delivery_profile.get("filler_total", 0)}</strong> fillers</span>'
                    f'<span class="pw-delivery__item"><strong>{_delivery_profile.get("pause_count", 0)}</strong> long pauses</span>'
                    f'<span class="pw-delivery__item"><strong>{_delivery_profile.get("duration_s", 0):g}s</strong> spoken</span>'
                    f'<span class="{_band_cls}">{_band}</span>'
                    f"</div>",
                    unsafe_allow_html=True,
                )
                for _tip in _delivery_profile.get("tips", [])[:3]:
                    st.markdown(f"- {_tip}")

            _fup_pairs = ev.get("followups") or []
            if _fup_pairs:
                st.markdown("**🤔 Follow-ups asked**")
                for _k, _pair in enumerate(_fup_pairs, 1):
                    _q_text = _pair.get("question", "")
                    _a_text = _pair.get("answer") or "_(no answer)_"
                    st.markdown(f"{_k}. *{_q_text}*  \n   → {_a_text}")
                    _fd = _pair.get("delivery")
                    if _fd:
                        st.caption(
                            f"🎙️ {_fd.get('wpm') or '—'} wpm · {_fd.get('filler_total', 0)} fillers · "
                            f"{_fd.get('pause_count', 0)} long pauses · {_fd.get('band', '')}"
                        )

    # Next steps
    if next_steps:
        st.markdown("#### Next Steps")
        for step_text in next_steps[:5]:
            st.markdown(f"→ {step_text}")

    # Save session button
    st.markdown("---")
    if st.button("💾 Save Session & Generate Roadmap", use_container_width=False):
        uid = st.session_state.current_user_id
        if not uid:
            st.warning("Please set up your profile first to save results.")
            return

        with st.spinner("Saving session and generating personalised roadmap…"):
            try:
                role = st.session_state.get("_interview_role", "Software Engineer")
                difficulty = st.session_state.get("_interview_difficulty", "Medium")
                questions_data = st.session_state.questions
                answers_data = [st.session_state.answers.get(i, "") for i in range(len(questions_data))]
                scores_data = evaluations

                # Session-level speaking summary (None for written interviews)
                _spoken = [p for p in st.session_state.delivery_profiles.values() if p]
                for _ev in evaluations:
                    _spoken.extend(
                        _pair["delivery"]
                        for _pair in (_ev.get("followups") or [])
                        if _pair.get("delivery")
                    )
                _delivery_summary = _delivery.summarize(_spoken)

                session_row = database.save_session(
                    user_id=uid,
                    role=role,
                    difficulty=difficulty,
                    questions=questions_data,
                    answers=answers_data,
                    scores=scores_data,
                    overall_score=overall,
                    delivery=_delivery_summary,
                )

                # Generate roadmap
                # Use gap analysis result if available, otherwise fall back to profile
                gap_result = st.session_state.get("_gap_result", {})
                missing_skills = gap_result.get("missing_skills", [])
                if not missing_skills:
                    p = st.session_state.current_profile
                    missing_skills = p.get("missing_skills", []) if p else []
                    if isinstance(missing_skills, str):
                        try:
                            missing_skills = json.loads(missing_skills)
                        except Exception:
                            missing_skills = []

                roadmap_tasks = interview_agent.generate_roadmap(role, missing_skills, session_summary)
                database.save_roadmap_tasks(uid, roadmap_tasks, session_id=session_row.get("id"))

                governance.log_event(
                    "session_saved",
                    uid,
                    f"session_id={session_row.get('id')}",
                    f"roadmap_tasks={len(roadmap_tasks)}",
                )

                st.cache_data.clear()  # invalidate cached KPIs after new session
                st.success("✅ Session saved and roadmap generated! Visit **Learning Roadmap** to view your plan.")
            except Exception as exc:
                st.error(f"Save failed: {exc}")


# ---------------------------------------------------------------------------
# 8. Performance Dashboard
# ---------------------------------------------------------------------------
def show_performance_dashboard():
    st.title("📈 Performance Dashboard")

    uid = st.session_state.current_user_id or 0
    try:
        summary = _cached_performance_summary(uid)
        sessions = database.get_sessions_for_user(uid)
    except Exception as exc:
        st.error(f"Could not load dashboard data: {exc}")
        return

    # KPI tiles
    t1, t2, t3, t4 = st.columns(4)
    with t1:
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value">{summary["total_sessions"]}</span>'
            f'<span class="pw-metric__label">Sessions</span></div>',
            unsafe_allow_html=True,
        )
    with t2:
        avg = summary["avg_score"]
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value">{avg:.1f}</span>'
            f'<span class="pw-metric__label">Avg Score</span></div>',
            unsafe_allow_html=True,
        )
    with t3:
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value" style="font-size:1.1rem;">'
            f'{summary["best_role"] or "—"}</span>'
            f'<span class="pw-metric__label">Best Role</span></div>',
            unsafe_allow_html=True,
        )
    with t4:
        trend = summary["improvement_trend"]
        icon = "📈" if trend == "Improving" else ("📉" if trend == "Declining" else "➡️")
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value" style="font-size:1.6rem;">{icon}</span>'
            f'<span class="pw-metric__label">{trend}</span></div>',
            unsafe_allow_html=True,
        )

    # Score history chart
    try:
        fig_hist = analytics.plot_score_history(sessions)
        st.plotly_chart(fig_hist, use_container_width=True)
    except Exception as exc:
        st.warning(f"Score history chart unavailable: {exc}")

    # Speaking delivery — only sessions answered in Live mode carry these numbers
    _delivery_rows = [d for d in (analytics.session_delivery(s) for s in sessions) if d.get("avg_wpm")]
    if _delivery_rows:
        latest = _delivery_rows[0]  # sessions are newest-first
        st.markdown("#### 🎙️ Speaking Delivery")
        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown(
                f'<div class="pw-metric"><span class="pw-metric__value">{latest.get("avg_wpm")}</span>'
                f'<span class="pw-metric__label">Latest Pace (wpm)</span></div>',
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                f'<div class="pw-metric"><span class="pw-metric__value">{latest.get("avg_filler_per_answer", 0)}</span>'
                f'<span class="pw-metric__label">Fillers / Answer</span></div>',
                unsafe_allow_html=True,
            )
        with p3:
            st.markdown(
                f'<div class="pw-metric"><span class="pw-metric__value">{latest.get("pause_total", 0)}</span>'
                f'<span class="pw-metric__label">Long Pauses (last session)</span></div>',
                unsafe_allow_html=True,
            )
        try:
            st.plotly_chart(analytics.plot_pace_history(sessions), use_container_width=True)
        except Exception as exc:
            st.warning(f"Pace chart unavailable: {exc}")
    else:
        st.caption("🎙️ No spoken answers recorded yet — run an interview in Live mode to track pace here.")

    # Category radar from latest session
    latest_scores = {}
    if sessions:
        latest = sessions[0]
        raw_scores = latest.get("scores_json")
        if raw_scores:
            try:
                evs = json.loads(raw_scores) if isinstance(raw_scores, str) else raw_scores
                for ev in evs:
                    qt = ev.get("question_type", "unknown")
                    latest_scores[qt] = ev.get("score", 0)
            except Exception:
                pass

    if latest_scores:
        try:
            fig_radar = analytics.plot_category_radar(latest_scores)
            st.plotly_chart(fig_radar, use_container_width=True)
        except Exception as exc:
            st.warning(f"Radar chart unavailable: {exc}")

    # Skill heatmap
    try:
        heatmap_df = analytics.compute_skill_heatmap_data(sessions)
        if not heatmap_df.empty:
            st.markdown("#### Skill Heatmap (Score by Role × Type)")
            st.dataframe(heatmap_df.style.format("{:.1f}"), use_container_width=True)
    except Exception as exc:
        st.warning(f"Skill heatmap unavailable: {exc}")

    # Recent sessions table
    if sessions:
        st.markdown("#### Recent Sessions")
        rows_html = ""
        for s in sessions[:10]:
            _pace = analytics.session_delivery(s).get("avg_wpm")
            rows_html += (
                f"<tr><td>{str(s.get('created_at', ''))[:10]}</td>"
                f"<td>{s.get('role', '—')}</td>"
                f"<td>{s.get('difficulty', '—')}</td>"
                f"<td>{s.get('overall_score', 0):.1f}</td>"
                f"<td>{f'{_pace} wpm' if _pace else '—'}</td></tr>"
            )
        st.markdown(
            f'<table class="pw-scorecard">'
            f'<thead><tr><th>Date</th><th>Role</th><th>Difficulty</th><th>Score</th><th>Pace</th></tr></thead>'
            f"<tbody>{rows_html}</tbody></table>",
            unsafe_allow_html=True,
        )
    else:
        st.info("No sessions recorded yet. Complete a Mock Interview to see data here.")


# ---------------------------------------------------------------------------
# 9. Learning Roadmap
# ---------------------------------------------------------------------------
def show_learning_roadmap():
    st.title("🗺️ Learning Roadmap")

    uid = st.session_state.current_user_id or 0
    try:
        tasks = database.get_roadmap_for_user(uid)
    except Exception as exc:
        st.error(f"Could not load roadmap: {exc}")
        return

    if not tasks:
        st.info("No roadmap tasks found. Complete a **Mock Interview** and save results to generate your roadmap.")
        return

    total = len(tasks)
    completed = sum(1 for t in tasks if t.get("status") == "completed")
    progress_pct = int(completed / total * 100) if total > 0 else 0

    st.progress(progress_pct / 100, text=f"Progress: {completed}/{total} tasks completed ({progress_pct}%)")

    # Roadmap progress chart
    try:
        fig_prog = analytics.plot_roadmap_progress(tasks)
        st.plotly_chart(fig_prog, use_container_width=True)
    except Exception as exc:
        st.warning(f"Roadmap chart unavailable: {exc}")

    # Group by priority
    priority_order = ["High", "Medium", "Low"]
    grouped: dict[str, list] = {p: [] for p in priority_order}
    for t in tasks:
        prio = t.get("priority", "Medium")
        grouped.setdefault(prio, []).append(t)

    priority_color = {"High": "pw-task-card--high", "Medium": "pw-task-card--medium", "Low": "pw-task-card--low"}
    badge_cls_map = {"High": "pw-badge-red", "Medium": "pw-badge-amber", "Low": "pw-badge-green"}

    for prio in priority_order:
        prio_tasks = grouped.get(prio, [])
        if not prio_tasks:
            continue
        st.markdown(f"#### {prio} Priority")
        for t in prio_tasks:
            task_id = t.get("id")
            done = t.get("status") == "completed"
            done_cls = "pw-task-card--done" if done else ""
            prio_badge = f'<span class="pw-badge {badge_cls_map.get(prio, "pw-badge-gray")}">{prio}</span>'
            topic = t.get("topic") or t.get("task_title", "").split(":")[0] if t.get("task_title") else "—"
            url = t.get("resource_url", "")
            link_html = f'<a href="{url}" target="_blank">📎 Resource</a>' if url else ""
            est_days = t.get("estimated_days")
            days_html = f" ⏱ {est_days} days" if est_days else ""

            st.markdown(
                f'<div class="pw-task-card {priority_color.get(prio, "")} {done_cls}">'
                f'<div style="flex:1;">'
                f'<p class="pw-task-card__title">{t.get("task_title", "Untitled")}</p>'
                f'<p class="pw-task-card__meta">{prio_badge} &nbsp; <span class="pw-badge pw-badge-blue">{topic}</span> &nbsp; {link_html}{days_html}</p>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

            # Checkbox to mark complete
            checked = st.checkbox(
                "Mark as complete",
                value=done,
                key=f"task_check_{task_id}",
            )
            if checked != done:
                new_status = "completed" if checked else "pending"
                try:
                    database.update_roadmap_task_status(task_id, new_status)
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not update task status: {exc}")


# ---------------------------------------------------------------------------
# 10. Governance & Audit
# ---------------------------------------------------------------------------
def show_governance_audit():
    st.title("🔐 Governance & Audit")

    try:
        audit = governance.get_audit_summary()
    except Exception as exc:
        st.error(f"Could not load audit summary: {exc}")
        audit = {"total_events": 0, "flagged_count": 0, "event_type_counts": {}, "recent_events": []}

    # KPI tiles
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value">{audit["total_events"]}</span>'
            f'<span class="pw-metric__label">Total Events</span></div>',
            unsafe_allow_html=True,
        )
    with g2:
        flagged = audit["flagged_count"]
        flag_color = "#EF4444" if flagged > 0 else "#22C55E"
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value" style="color:{flag_color};">{flagged}</span>'
            f'<span class="pw-metric__label">Flagged Events</span></div>',
            unsafe_allow_html=True,
        )
    with g3:
        event_types = len(audit.get("event_type_counts", {}))
        st.markdown(
            f'<div class="pw-metric"><span class="pw-metric__value">{event_types}</span>'
            f'<span class="pw-metric__label">Event Types</span></div>',
            unsafe_allow_html=True,
        )

    # Event type breakdown
    et_counts = audit.get("event_type_counts", {})
    if et_counts:
        st.markdown("**Event Breakdown**")
        for et, cnt in sorted(et_counts.items(), key=lambda x: -x[1]):
            st.markdown(f'- `{et}`: **{cnt}**')

    # Recent events table
    recent = audit.get("recent_events", [])
    if recent:
        st.markdown("#### Recent Events (last 10)")
        rows_html = ""
        for ev in reversed(recent[-10:]):
            flag_indicator = "🚩" if ev.get("flagged") else "✅"
            ts = str(ev.get("timestamp", ""))[:19]
            et = ev.get("event_type", "—")
            uid = ev.get("user_id", "—")
            rows_html += (
                f"<tr><td>{ts}</td><td>{et}</td>"
                f"<td>{uid}</td><td>{flag_indicator}</td></tr>"
            )
        st.markdown(
            f'<table class="pw-scorecard">'
            f'<thead><tr><th>Timestamp</th><th>Event Type</th><th>User</th><th>Flagged</th></tr></thead>'
            f"<tbody>{rows_html}</tbody></table>",
            unsafe_allow_html=True,
        )

    # Responsible AI statement
    st.markdown("#### Responsible AI Statement")
    from src.governance import RESPONSIBLE_AI_STATEMENT
    st.markdown(
        f'<div class="pw-card"><p class="pw-card__body">{RESPONSIBLE_AI_STATEMENT}</p></div>',
        unsafe_allow_html=True,
    )

    # Full disclaimer
    st.markdown("#### Disclaimer")
    from src.guardrails import DISCLAIMER_TEXT
    st.markdown(
        f'<div class="pw-disclaimer">'
        f'<span class="pw-disclaimer__icon">⚠️</span>'
        f'<span class="pw-disclaimer__text">{DISCLAIMER_TEXT}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # References & Citations
    st.markdown("#### References & Citations")
    _refs = [
        ('[1] Lewis, P. et al. (2020). "Retrieval-Augmented Generation for '
         'Knowledge-Intensive NLP Tasks." NeurIPS 2020.', "https://arxiv.org/abs/2005.11401"),
        ('[2] IBM (2023). "IBM watsonx.ai Documentation." IBM Cloud Docs.',
         "https://www.ibm.com/docs/en/watsonx"),
        ('[3] Johnson, J. et al. (2019). "Billion-scale similarity search with GPUs." '
         'IEEE TPAMI. (FAISS)', "https://arxiv.org/abs/1702.08734"),
        ('[4] Reimers, N. & Gurevych, I. (2019). "Sentence-BERT: Sentence Embeddings '
         'using Siamese BERT Networks." EMNLP 2019.', "https://arxiv.org/abs/1908.10084"),
        ('[5] IBM (2024). "Responsible AI Principles." IBM Research.',
         "https://www.ibm.com/artificial-intelligence/responsible-ai"),
        ('[6] Perez, F. & Ribeiro, I. (2022). "Ignore Previous Prompt: Attack Techniques '
         'for Language Models." NeurIPS ML Safety Workshop.',
         "https://arxiv.org/abs/2211.09527"),
    ]
    refs_html = "<ul class='pw-citation-list'>"
    for text, url in _refs:
        refs_html += f'<li><a href="{url}" target="_blank">{text}</a></li>'
    refs_html += "</ul>"
    st.markdown(refs_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 11. Ask PrepWise — floating assistant chat
# ---------------------------------------------------------------------------

def show_assistant():
    st.title("🤖 Ask PrepWise")
    st.caption(
        "Ask anything about interviews, roles, feedback or your roadmap. "
        "Answers are grounded in the RAG knowledge base and keep the conversation context."
    )

    if st.session_state.assistant_messages:
        if st.button("🧹 Clear conversation", use_container_width=False):
            st.session_state.assistant_messages = []
            st.rerun()

    for _msg in st.session_state.assistant_messages:
        with st.chat_message(
            _msg.get("role", "assistant"),
            avatar="🧑‍🎓" if _msg.get("role") == "user" else "🎯",
        ):
            st.markdown(_msg.get("content", ""))

    if not st.session_state.assistant_messages:
        st.markdown(
            '<div class="pw-alert pw-alert--info">Try: “How should I structure a system design answer?” '
            "or “What gaps should I close for a Data Scientist role?”</div>",
            unsafe_allow_html=True,
        )

    _prompt = st.chat_input("Ask your question…")
    if not _prompt:
        return

    try:
        _clean, _warns = guardrails.sanitize_input(_prompt)
        for _w in _warns:
            st.warning(_w)
    except ValueError as exc:
        st.error(f"Input blocked: {exc}")
        return

    _history = list(st.session_state.assistant_messages)
    st.session_state.assistant_messages.append({"role": "user", "content": _clean})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(_clean)

    with st.chat_message("assistant", avatar="🎯"):
        with st.spinner("Thinking…"):
            try:
                _context = retrieve_context(_clean, top_k=4)
            except Exception:  # noqa: BLE001
                _context = []
            _reply = interview_agent.answer_doubt(_clean, history=_history, context=_context)
        st.markdown(_reply)

    st.session_state.assistant_messages.append({"role": "assistant", "content": _reply})
    try:
        governance.log_event(
            "assistant_chat",
            st.session_state.current_user_id or 0,
            _clean[:200],
            _reply[:200],
        )
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Floating assistant button — visible on every page except the assistant itself
# ---------------------------------------------------------------------------
if st.session_state.get("current_page") != "🤖 Ask PrepWise":
    st.markdown(
        '<a class="pw-fab" href="?page=ask" target="_self" title="Ask PrepWise a question">💬</a>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Login Page
# ---------------------------------------------------------------------------
def show_login():
    st.title("🔐 Sign In to PrepWise AI")
    st.markdown("Enter your email to access your profile and interview history.")

    with st.form("login_form"):
        email = st.text_input("Email Address", placeholder="you@example.com")
        submitted = st.form_submit_button("🔑 Sign In", use_container_width=True)

    if submitted:
        email_clean = email.strip().lower()
        if not email_clean or "@" not in email_clean:
            st.error("Please enter a valid email address.")
            return

        user = database.get_user_by_email(email_clean)
        if user is None:
            st.error("No account found with that email. Please check or create a profile first.")
            return

        # Load user's profile
        conn = database._connect()
        try:
            row = conn.execute(
                """
                SELECT u.*, p.resume_text, p.target_role, p.experience_years,
                       p.skills_json, p.updated_at as profile_updated_at
                FROM users u
                LEFT JOIN profiles p ON p.user_id = u.id
                WHERE u.id = ?
                """,
                (user["id"],),
            ).fetchone()
            if row:
                data = database._row_to_dict(row)
                skills = data.pop("skills_json", None)
                if skills:
                    try:
                        data["skills"] = json.loads(skills)
                    except Exception:
                        data["skills"] = []
                else:
                    data["skills"] = []
                st.session_state.current_user_id = user["id"]
                st.session_state.current_profile = {
                    "name": data["name"],
                    "email": data["email"],
                    "target_role": data.get("target_role"),
                    "experience_years": data.get("experience_years", 0),
                    "resume_text": data.get("resume_text", ""),
                    "skills": data.get("skills", []),
                }
                # Set email in query param for easy return
                st.query_params["email"] = email_clean
                st.rerun()
        finally:
            conn.close()

    st.markdown("--- ")
    st.markdown("Don't have an account? Go to **Profile Setup** to create one.")
    if st.button("👤 Create Profile →", use_container_width=True):
        st.session_state["current_page"] = "👤 Profile Setup"
        st.rerun()


# ===========================================================================
# Router — driven by st.session_state["current_page"]
# ===========================================================================

# Require login for all pages except Profile Setup (create account) and Login
_public_pages = {"👤 Profile Setup", "🔐 Login"}
if st.session_state.current_user_id is None and st.session_state.current_page not in _public_pages:
    st.session_state["current_page"] = "🔐 Login"

match st.session_state["current_page"]:
    case "🏠 Home":
        show_home()
    case "👤 Profile Setup":
        show_profile_setup()
    case "📄 Resume Analyzer":
        show_resume_analyzer()
    case "🔍 Job Role Analyzer":
        show_job_role_analyzer()
    case "📚 Question Bank":
        show_question_bank()
    case "🎤 Mock Interview":
        show_mock_interview()
    case "📊 Evaluation Results":
        show_evaluation_results()
    case "📈 Performance Dashboard":
        show_performance_dashboard()
    case "🗺️ Learning Roadmap":
        show_learning_roadmap()
    case "🔐 Governance & Audit":
        show_governance_audit()
    case "🤖 Ask PrepWise":
        show_assistant()
    case "🔐 Login":
        show_login()
    case _:
        st.error(f"Unknown page: {st.session_state['current_page']}")
