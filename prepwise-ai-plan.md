# PrepWise AI — Implementation Plan
## AICTE / IBM SkillsBuild 2026 · Problem Statement No. 22 · Interview Trainer Agent

---

## Top-Level Overview

**Goal:** Build *PrepWise AI*, a production-ready Agentic AI RAG application that coaches job seekers through end-to-end interview preparation — resume analysis, role gap identification, RAG-grounded question generation, mock interview sessions, AI-scored answer evaluation, and adaptive learning roadmaps.

**Approach:** A single-entry Streamlit app (`app.py`) backed by modular Python source modules (`src/`), a SQLite persistence layer, a FAISS vector store seeded from curated Q&A data, and IBM watsonx.ai (`ibm/granite-4-h-small`) as the LLM. All modules auto-initialize on first launch. A guardrails + governance layer wraps every LLM call.

**Tech Stack:** Python 3.11+, Streamlit, IBM watsonx.ai SDK, LangChain, sentence-transformers (`all-MiniLM-L6-v2`), FAISS (CPU), PyMuPDF, Plotly, SQLite3.

**Non-Goals:**
- No cloud deployment (local run only for submission)
- No multi-tenant authentication (single-user session per run)
- No paid vector DB (FAISS only)

**Files to be generated (15 total):**

```
interview-trainer-agent/
├── app.py
├── requirements.txt
├── .env
├── README.md
├── .streamlit/
│   └── config.toml
├── assets/
│   └── style.css
├── src/
│   ├── __init__.py
│   ├── database.py
│   ├── watsonx_client.py
│   ├── analyzer.py
│   ├── rag_engine.py
│   ├── interview_agent.py
│   ├── analytics.py
│   ├── guardrails.py
│   └── governance.py
├── data/
│   └── cleaned_interview_qa.csv
└── logs/
    └── .gitkeep
```

---

## Sub-Task 1 — Project Scaffold & Configuration

**Status:** [ ] pending

**Intent:** Establish the directory skeleton, environment template, Streamlit theme, and dependency manifest so every subsequent sub-task has a stable foundation to build on.

**Expected Outcomes:**
- `requirements.txt` with all pinned dependencies exists and is pip-installable
- `.env` template documents every required credential variable with safe placeholder values
- `.streamlit/config.toml` applies the IBM Blue corporate theme and hides default Streamlit chrome
- `assets/style.css` contains the full custom CSS design system
- `logs/.gitkeep` ensures the audit-log directory is tracked by git
- `src/__init__.py` exists so `src` is a proper Python package
- `README.md` includes setup, run instructions, and responsible AI notice

**Todo List:**
1. Create `requirements.txt` with pinned versions:
   - `streamlit==1.45.1`
   - `ibm-watsonx-ai==1.3.11`
   - `langchain==0.3.25`
   - `langchain-community==0.3.24`
   - `sentence-transformers==3.4.1`
   - `faiss-cpu==1.11.0`
   - `PyMuPDF==1.25.5`
   - `plotly==6.1.1`
   - `pandas==2.2.3`
   - `python-dotenv==1.1.0`
   - `Pillow==11.2.1`
   - `numpy==2.2.6`
2. Create `.env` with placeholder keys: `IBM_WATSONX_API_KEY`, `IBM_WATSONX_PROJECT_ID`, `IBM_WATSONX_URL`, `DEMO_MODE` (default `false`)
3. Create `.streamlit/config.toml` — set `primaryColor="#0F62FE"`, `backgroundColor="#0F172A"`, `secondaryBackgroundColor="#1E293B"`, `textColor="#F8FAFC"`, hide toolbar/footer/menu
4. Create `assets/style.css` — define CSS variables, card components, badge variants, KPI metric tiles, scorecard tables, header banner, disclaimer strip, scrollbar overrides, button styles, sidebar nav styles
5. Create `logs/.gitkeep`
6. Create `src/__init__.py` (empty)
7. Create `README.md` — project title, architecture diagram (text), setup steps, run command, responsible AI section, citations

**Relevant Context:**
- IBM Blue: `#0F62FE`; deep navy: `#0F172A`; slate: `#1E293B`; text: `#F8FAFC`; accent green: `#22C55E`; accent amber: `#F59E0B`; danger red: `#EF4444`
- Streamlit CSS injection via `st.markdown("<style>…</style>", unsafe_allow_html=True)`
- Hide Streamlit default elements: `#MainMenu {visibility:hidden}`, `footer {visibility:hidden}`, `header {visibility:hidden}`

---

## Sub-Task 2 — SQLite Database Layer (`src/database.py`)

**Status:** [ ] pending

**Intent:** Provide a zero-setup persistence layer that auto-creates all tables and indices on first import, with clean CRUD helpers used by every other module.

**Expected Outcomes:**
- Running `python -c "from src.database import init_db; init_db()"` creates `data/prepwise.db` with all tables
- All CRUD helpers return typed Python dicts/lists (no raw `sqlite3.Row` leakage)
- Foreign key constraints enforced with `PRAGMA foreign_keys = ON`

**Todo List:**
1. Define `init_db()` — creates `data/prepwise.db` if absent, runs all `CREATE TABLE IF NOT EXISTS` statements with `PRAGMA foreign_keys = ON`
2. Define `users` table: `id` (PK INTEGER), `name` TEXT NOT NULL, `email` TEXT UNIQUE, `created_at` DATETIME DEFAULT CURRENT_TIMESTAMP
3. Define `profiles` table: `id` (PK), `user_id` (FK→users), `resume_text` TEXT, `target_role` TEXT, `experience_years` INTEGER, `skills_json` TEXT, `updated_at` DATETIME
4. Define `interview_sessions` table: `id` (PK), `user_id` (FK→users), `role` TEXT, `difficulty` TEXT, `questions_json` TEXT, `answers_json` TEXT, `scores_json` TEXT, `overall_score` REAL, `created_at` DATETIME
5. Define `roadmap_tasks` table: `id` (PK), `user_id` (FK→users), `session_id` (FK→interview_sessions nullable), `task_title` TEXT, `resource_url` TEXT, `priority` TEXT CHECK(priority IN ('High','Medium','Low')), `status` TEXT DEFAULT 'pending', `due_date` DATE
6. Define `audit_logs` table: `id` (PK), `event_type` TEXT, `user_id` INTEGER, `payload_hash` TEXT, `flagged` INTEGER DEFAULT 0, `created_at` DATETIME
7. Add indices: `idx_sessions_user_id`, `idx_roadmap_user_id`, `idx_audit_event_type`
8. Implement helpers: `upsert_user()`, `get_or_create_profile()`, `save_session()`, `get_sessions_for_user()`, `save_roadmap_tasks()`, `get_roadmap_for_user()`, `log_audit_event()`

**Relevant Context:**
- DB file path: `data/prepwise.db` (created relative to project root)
- `skills_json` stores a JSON-serialized list of skill strings
- `questions_json`, `answers_json`, `scores_json` store JSON-serialized lists
- All datetime columns use ISO-8601 strings via `datetime.utcnow().isoformat()`

---

## Sub-Task 3 — IBM watsonx.ai Client (`src/watsonx_client.py`)

**Status:** [ ] pending

**Intent:** Encapsulate all IBM watsonx.ai SDK interactions in one place so every other module gets LLM completions through a single, guardrail-wrapped interface that gracefully falls back to demo mode.

**Expected Outcomes:**
- `get_client()` returns a configured `ModelInference` instance or raises a clear `EnvironmentError`
- `generate_text(prompt, params)` returns a string; on SDK error returns a safe fallback string and logs the error
- `DEMO_MODE=true` in `.env` bypasses all SDK calls and returns canned responses
- Model ID, URL, and project ID are read exclusively from environment variables

**Todo List:**
1. Import `ibm_watsonx_ai` `ModelInference` and `Credentials`; load `.env` via `python-dotenv`
2. Define `get_client()` — read `IBM_WATSONX_API_KEY`, `IBM_WATSONX_URL`, `IBM_WATSONX_PROJECT_ID`; construct and cache `ModelInference` with model `ibm/granite-4-h-small`
3. Define default `GenParams`: `max_new_tokens=1024`, `temperature=0.7`, `top_p=0.95`, `repetition_penalty=1.1`
4. Define `generate_text(prompt: str, params: dict = None) -> str` — check `DEMO_MODE` env var first; call `client.generate_text()`; handle `Exception` with fallback string + `st.warning()` display
5. Define `DEMO_RESPONSES` dict with canned answers keyed by task type (`"questions"`, `"evaluation"`, `"roadmap"`, `"analysis"`) for offline demo mode
6. Expose `is_demo_mode() -> bool` utility

**Relevant Context:**
- Model: `ibm/granite-4-h-small`
- Credentials object: `Credentials(url=url, api_key=api_key)`
- SDK method: `ModelInference(model_id=..., credentials=..., project_id=...).generate_text(prompt=..., params=...)`

---

## Sub-Task 4 — RAG Pipeline (`src/rag_engine.py`)

**Status:** [ ] pending

**Intent:** Build the retrieval-augmented generation layer that chunks, embeds, and indexes the curated Q&A corpus so the question generator and evaluator always retrieve semantically relevant context before prompting the LLM.

**Expected Outcomes:**
- `init_rag()` loads or builds the FAISS index from `data/cleaned_interview_qa.csv` on startup; subsequent calls hit cache
- `retrieve_context(query, top_k=5)` returns a list of relevant Q&A strings with source metadata
- Index is persisted to `data/faiss_index/` so rebuild is skipped on subsequent runs
- If CSV is missing or empty, returns empty context gracefully (no crash)

**Todo List:**
1. Create `data/cleaned_interview_qa.csv` with columns: `role`, `difficulty`, `question`, `ideal_answer`, `topic`, `source` — seed with ≥60 rows covering roles: Software Engineer, Data Scientist, Product Manager, Business Analyst, DevOps Engineer; difficulties: Easy/Medium/Hard
2. Implement `load_documents()` — reads CSV, formats each row as `"Q: {question}\nA: {ideal_answer}\nRole: {role} | Topic: {topic}"` text chunks
3. Implement `build_index(chunks: list[str])` — uses `SentenceTransformer("all-MiniLM-L6-v2")` to encode chunks into float32 numpy array; builds `faiss.IndexFlatIP` (inner product after L2-normalizing vectors); saves index + chunk list to `data/faiss_index/`
4. Implement `load_index()` — loads persisted FAISS index and chunk metadata from disk
5. Implement `init_rag()` — checks if `data/faiss_index/index.faiss` exists; loads if present, builds if not; stores in module-level cache
6. Implement `retrieve_context(query: str, role: str = None, top_k: int = 5) -> list[str]` — encodes query, runs FAISS search, optionally post-filters by role, returns top-k chunk strings
7. Implement `augment_prompt(base_prompt: str, context_chunks: list[str]) -> str` — prepends a `### Retrieved Context` block to `base_prompt` with numbered citations

**Relevant Context:**
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (384-dim, cosine similarity via inner product on normalized vectors)
- FAISS index type: `IndexFlatIP` for exact cosine search (corpus is small enough)
- Persist: `faiss.write_index()` + `pickle.dump()` for chunk list
- CSV seed data covers behavioral, technical, and situational question types

---

## Sub-Task 5 — Resume & Job Role Analyzer (`src/analyzer.py`)

**Status:** [ ] pending

**Intent:** Extract structured information from uploaded resumes (PDF/text) and job descriptions, then produce a skills-gap analysis that feeds downstream question generation and roadmap creation.

**Expected Outcomes:**
- `parse_resume_pdf(uploaded_file) -> str` extracts clean text from a Streamlit `UploadedFile` PDF using PyMuPDF
- `extract_skills(text: str) -> list[str]` returns a deduplicated skill list using keyword matching + LLM extraction
- `analyze_gap(resume_text, target_role, jd_text=None) -> dict` returns `{present_skills, missing_skills, fit_score, summary}`
- All LLM calls go through `watsonx_client.generate_text()`

**Todo List:**
1. Implement `parse_resume_pdf(uploaded_file) -> str` — open with `fitz.open(stream=uploaded_file.read(), filetype="pdf")`; iterate pages, extract text; strip excess whitespace; return joined string
2. Define `SKILL_TAXONOMY` dict mapping roles to canonical skill lists (SE, DS, PM, BA, DevOps — ≥15 skills each)
3. Implement `extract_skills(text: str) -> list[str]` — first pass: keyword match against flat SKILL_TAXONOMY values; second pass: LLM prompt to extract additional skills not in taxonomy; deduplicate and return sorted list
4. Implement `analyze_gap(resume_text: str, target_role: str, jd_text: str = None) -> dict` — compute set difference between extracted skills and role taxonomy; build LLM prompt for narrative summary + fit score 0–100; return structured dict
5. Implement `extract_role_requirements(jd_text: str) -> dict` — parse a job description for required skills, years of experience, and key responsibilities via LLM

**Relevant Context:**
- PyMuPDF: `import fitz`; `fitz.open(stream=bytes, filetype="pdf")`
- Skills gap `fit_score` = `len(present_skills) / len(role_taxonomy_skills) * 100`
- LLM prompt pattern: system role + structured JSON output request; parse response with `json.loads()` + fallback to regex

---

## Sub-Task 6 — Interview Agent & Question Generator (`src/interview_agent.py`)

**Status:** [ ] pending

**Intent:** Orchestrate the full mock interview flow — generate role-specific, difficulty-calibrated questions grounded in RAG context, manage session state, and produce a structured evaluation when the user completes the session.

**Expected Outcomes:**
- `generate_questions(role, difficulty, skills, num_q=7) -> list[dict]` returns structured questions with type tags
- `evaluate_answer(question, answer, context) -> dict` returns `{score_0_10, feedback, strengths, improvements, keywords_hit}`
- `score_session(evaluations: list[dict]) -> dict` returns `{overall_score, category_scores, verdict, next_steps}`
- All outputs are JSON-parseable dicts; raw LLM strings are parsed with fallback handling

**Todo List:**
1. Implement `generate_questions(role: str, difficulty: str, skills: list[str], num_q: int = 7) -> list[dict]` — call `rag_engine.retrieve_context()` for grounding; build structured prompt requesting JSON array of `{id, type, question, hint, expected_keywords}`; parse and validate response
2. Define question type distribution: 3 technical, 2 behavioral, 1 situational, 1 role-specific for a 7-question session
3. Implement `evaluate_answer(question: dict, answer: str, retrieved_context: list[str]) -> dict` — build evaluation prompt with question, ideal context, and user answer; request JSON `{score, feedback, strengths, improvements, keywords_hit}`; validate score is 0–10 float
4. Implement `score_session(evaluations: list[dict]) -> dict` — compute mean overall score; group scores by question type; map mean to verdict string (`Excellent ≥8`, `Good ≥6`, `Needs Work ≥4`, `Insufficient <4`); generate `next_steps` list
5. Implement `generate_roadmap(role: str, missing_skills: list[str], session_scores: dict) -> list[dict]` — prompt LLM for `{task_title, resource_url, priority, estimated_days, topic}` per skill gap; return list; persist via `database.save_roadmap_tasks()`

**Relevant Context:**
- Session state is managed in `st.session_state` in `app.py`; this module is stateless
- LLM JSON parsing: try `json.loads(response)`; on failure, use regex to extract JSON block between `{` and `}`
- Question types: `"technical"`, `"behavioral"`, `"situational"`, `"role_specific"`

---

## Sub-Task 7 — Guardrails & Governance (`src/guardrails.py` + `src/governance.py`)

**Status:** [ ] pending

**Intent:** Wrap every user input and LLM output with safety checks, PII scrubbing, prompt injection detection, and audit logging so the application meets IBM Responsible AI standards.

**Expected Outcomes:**
- `sanitize_input(text: str) -> tuple[str, list[str]]` returns cleaned text + list of detected issues
- `validate_output(text: str) -> tuple[str, bool]` returns cleaned output + grounded flag
- Every LLM call event is appended to `logs/governance_audit.jsonl` as a structured JSON line
- PII (email, phone, SSN patterns) is masked before text reaches the LLM
- Prompt injection patterns (`ignore previous instructions`, `jailbreak`, `DAN`, etc.) are detected and blocked

**Todo List:**
1. In `src/guardrails.py`: define `PII_PATTERNS` dict of compiled regexes for email, phone, SSN, credit card, Aadhaar
2. Implement `mask_pii(text: str) -> tuple[str, list[str]]` — replace each PII match with `[REDACTED-TYPE]`; return masked text + list of types found
3. Implement `detect_injection(text: str) -> bool` — check against a list of ≥15 injection/jailbreak phrases (case-insensitive)
4. Implement `sanitize_input(text: str) -> tuple[str, list[str]]` — run `mask_pii()` then `detect_injection()`; if injection detected, raise `ValueError("Potential prompt injection detected")`; return masked text + warnings
5. Implement `validate_output(text: str, context_chunks: list[str]) -> tuple[str, bool]` — check output length > 10 chars; check at least one keyword from context appears in output (grounding check); return text + `is_grounded` bool
6. In `src/governance.py`: implement `log_event(event_type: str, user_id: int, input_hash: str, output_hash: str, flagged: bool, metadata: dict)` — appends JSON line to `logs/governance_audit.jsonl`; also calls `database.log_audit_event()`
7. Implement `get_audit_summary() -> dict` — reads `logs/governance_audit.jsonl`; returns counts by event type, flagged count, total events
8. Add `DISCLAIMER_TEXT` constant string for display in UI

**Relevant Context:**
- PII masking happens BEFORE the LLM call; original text is never sent to watsonx
- `hashlib.sha256(text.encode()).hexdigest()[:16]` used for payload hashing in audit log
- `logs/governance_audit.jsonl` format: one JSON object per line, fields: `timestamp`, `event_type`, `user_id`, `input_hash`, `output_hash`, `flagged`, `metadata`

---

## Sub-Task 8 — Analytics Dashboard (`src/analytics.py`)

**Status:** [ ] pending

**Intent:** Compute all metrics and generate all Plotly figures for the performance dashboard so `app.py` calls a single function per chart and never contains business logic.

**Expected Outcomes:**
- `get_performance_summary(user_id) -> dict` returns KPI dict with keys: `total_sessions`, `avg_score`, `best_role`, `improvement_trend`
- `plot_score_history(sessions) -> go.Figure` returns a Plotly line chart of session scores over time
- `plot_category_radar(scores_dict) -> go.Figure` returns a radar/spider chart of category scores
- `plot_roadmap_progress(tasks) -> go.Figure` returns a horizontal bar/Gantt-style task progress chart
- All figures use the IBM Blue corporate palette and transparent backgrounds

**Todo List:**
1. Implement `get_performance_summary(user_id: int) -> dict` — query `database.get_sessions_for_user()`; compute mean overall score, count sessions, find highest-scoring role, detect improvement trend (slope of last-5 scores)
2. Implement `plot_score_history(sessions: list[dict]) -> go.Figure` — Plotly `go.Scatter` with markers; x=date, y=overall_score; color `#0F62FE`; transparent bg; grid lines `#1E293B`
3. Implement `plot_category_radar(scores_dict: dict) -> go.Figure` — `go.Scatterpolar`; categories from question types; fill to axis; IBM Blue fill with 0.3 opacity
4. Implement `plot_roadmap_progress(tasks: list[dict]) -> go.Figure` — `go.Bar` horizontal; x=completion percentage; color by priority (High=`#EF4444`, Medium=`#F59E0B`, Low=`#22C55E`)
5. Implement `compute_skill_heatmap_data(sessions: list[dict]) -> pd.DataFrame` — pivot table of score by role and question type for Plotly heatmap

**Relevant Context:**
- Plotly figure template: `plotly_dark` as base; override bg to `rgba(0,0,0,0)` for transparent card embedding
- All figures returned as `go.Figure` objects; rendered in `app.py` via `st.plotly_chart(fig, use_container_width=True)`

---

## Sub-Task 9 — Main Application (`app.py`)

**Status:** [ ] pending

**Intent:** Wire all modules into a cohesive Streamlit single-page app with tabbed navigation, branded header, session state management, and consistent CSS application. This is the entry point.

**Expected Outcomes:**
- `streamlit run app.py` launches without errors on a clean install
- All 10 functional modules are accessible via sidebar navigation
- Auto-initialization (DB + FAISS) runs silently on first launch
- Governance disclaimer is visible on every page
- Demo mode toggle in sidebar works without credentials

**Todo List:**
1. Import all `src.*` modules; call `database.init_db()` and `rag_engine.init_rag()` inside `@st.cache_resource` wrappers so they run once per server session
2. Load and inject `assets/style.css` via `st.markdown()` at app start
3. Define sidebar: logo/title area, demo mode toggle, navigation radio (10 pages), governance audit link, disclaimer strip
4. Implement **Page 0 – Home Dashboard**: KPI metric cards (sessions, avg score, improvement), welcome message, quick-start CTA buttons
5. Implement **Page 1 – Profile Setup**: name/email inputs, PDF upload for resume, target role selector, experience slider; save to DB on submit
6. Implement **Page 2 – Resume Analyzer**: display extracted skills as badges, fit score gauge, skills gap table, download analysis button
7. Implement **Page 3 – Job Role Analyzer**: JD text area input, extracted requirements display, role-skill alignment matrix
8. Implement **Page 4 – Question Bank** (RAG Browse): search box → `rag_engine.retrieve_context()` → display results with source citations
9. Implement **Page 5 – Mock Interview**: multi-step form; show questions one at a time; collect answers; progress bar; submit for evaluation
10. Implement **Page 6 – Evaluation Results**: scorecard table with per-question scores, feedback, strengths/improvements; overall score badge; radar chart
11. Implement **Page 7 – Performance Dashboard**: session history line chart, radar chart, role comparison; KPI tiles
12. Implement **Page 8 – Learning Roadmap**: task cards grouped by priority; status toggle checkboxes; progress bar; roadmap Gantt chart
13. Implement **Page 9 – Governance & Audit**: audit summary KPIs; last-10 events table; disclaimer; responsible AI statement; references
14. Add `st.spinner()` wrappers around all LLM calls; `st.error()` for all exception catches; never let an unhandled exception reach Streamlit's default red-box UI

**Relevant Context:**
- `st.session_state` keys: `current_user_id`, `current_profile`, `active_session`, `questions`, `answers`, `evaluations`
- `@st.cache_resource` for DB connection and FAISS index (run once per server lifetime)
- `@st.cache_data(ttl=300)` for analytics queries
- Navigation via `st.sidebar.radio()` returning page name; use `match` statement (Python 3.10+) to route

---

## Sub-Task 10 — Validation & Smoke Test

**Status:** [ ] pending

**Intent:** Confirm the entire application launches cleanly, all auto-initialization paths execute without error, the demo mode works offline, and no import errors or missing-file crashes exist.

**Expected Outcomes:**
- `pip install -r requirements.txt` completes without conflicts
- `streamlit run app.py` reaches the browser UI with no terminal errors
- All 10 navigation pages render without exceptions (demo mode)
- `data/prepwise.db` and `data/faiss_index/` are created on first run
- `logs/governance_audit.jsonl` is written to on first LLM call

**Todo List:**
1. Verify all 15 files exist with correct relative paths
2. Check all `import` statements resolve (no circular imports between `src.*` modules)
3. Verify `src/database.py` `init_db()` creates all 5 tables and 3 indices without error
4. Verify `src/rag_engine.py` `init_rag()` builds FAISS index from CSV without error
5. Verify `src/watsonx_client.py` returns demo responses when `DEMO_MODE=true`
6. Verify all 10 pages render in demo mode without hitting the LLM
7. Fix any issues found in steps 1–6 before marking complete

**Relevant Context:**
- Run validation with `DEMO_MODE=true` in `.env` to avoid needing live IBM credentials
- Circular import risk: `guardrails.py` and `governance.py` both import `database.py`; they must NOT import each other
- `app.py` imports all `src.*` modules; `src.*` modules must NOT import `app.py`

---

## Dependency Version Matrix

| Package | Pinned Version | Purpose |
|---|---|---|
| `streamlit` | 1.45.1 | UI framework |
| `ibm-watsonx-ai` | 1.3.11 | LLM + embeddings SDK |
| `langchain` | 0.3.25 | Prompt templates, chain utilities |
| `langchain-community` | 0.3.24 | Community loaders |
| `sentence-transformers` | 3.4.1 | `all-MiniLM-L6-v2` local embeddings |
| `faiss-cpu` | 1.11.0 | Vector similarity search |
| `PyMuPDF` | 1.25.5 | PDF text extraction |
| `plotly` | 6.1.1 | Interactive charts |
| `pandas` | 2.2.3 | Data manipulation |
| `python-dotenv` | 1.1.0 | `.env` loading |
| `Pillow` | 11.2.1 | Image handling |
| `numpy` | 2.2.6 | Numerical ops |

---

## Design System Reference

### Color Palette
| Token | Hex | Usage |
|---|---|---|
| IBM Blue | `#0F62FE` | Primary CTA, links, accents |
| Deep Navy | `#0F172A` | App background |
| Slate | `#1E293B` | Card backgrounds, sidebar |
| Light Slate | `#334155` | Input borders, dividers |
| Text Primary | `#F8FAFC` | Body text |
| Text Muted | `#94A3B8` | Labels, captions |
| Success Green | `#22C55E` | Score badges ≥7, task complete |
| Amber | `#F59E0B` | Score badges 4–6, medium priority |
| Danger Red | `#EF4444` | Score badges <4, high priority |

### Component Inventory (CSS classes)
- `.pw-card` — rounded-lg card with slate bg and subtle border
- `.pw-badge` — inline pill badge with color variants: `.pw-badge-blue`, `.pw-badge-green`, `.pw-badge-amber`, `.pw-badge-red`
- `.pw-metric` — KPI tile with large numeric value + label
- `.pw-scorecard` — table with alternating row shading, sticky header
- `.pw-header` — full-width branded top banner with logo + tagline
- `.pw-disclaimer` — amber-bordered warning strip for responsible AI notice
- `.pw-citation` — small muted reference number block

---

## Responsible AI Commitments

1. **PII Protection** — Resume text is PII-masked before any LLM call; original text stored only locally in SQLite
2. **Grounded Outputs** — Every answer evaluation includes retrieved context; grounding flag logged
3. **Bias Mitigation** — Evaluation rubric is role-skill-based, not demographic; no personal attributes in prompts
4. **Audit Trail** — Every LLM interaction hashed and logged to `logs/governance_audit.jsonl`
5. **User Disclosure** — Disclaimer banner on every page; Governance page with full audit summary
6. **Offline Safety** — `DEMO_MODE` allows full app functionality review without live IBM credentials
