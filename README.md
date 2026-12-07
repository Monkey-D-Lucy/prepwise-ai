# PrepWise AI — IBM Watsonx-Powered Interview Coach

🔗 **Live Demo:** https://prepwise-ai-01.streamlit.app/

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.45-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![IBM Watsonx](https://img.shields.io/badge/IBM%20Watsonx-AI%20Platform-052F5B?logo=ibm&logoColor=white)](https://www.ibm.com/products/watsonx)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **PrepWise AI** is a full-featured, production-ready interview preparation platform powered by **IBM Watsonx.ai** and **Orchestrate**. It combines live voice mock interviews, AI-driven evaluation, personalized learning roadmaps, performance analytics, and a RAG-grounded Q&A assistant — all in a polished dark-theme Streamlit UI.

---

## 🎯 Key Features

| Feature | Description |
|---------|-------------|
| **🎙️ Live Mock Interviews** | Real-time voice interview with IBM Watsonx STT/TTS, browser microphone capture, and instant transcription. Type fallback available. |
| **🤖 AI Evaluation** | Watsonx Granite / Mixtral models score answers (0–10) across relevance, clarity, depth, STAR structure, and technical accuracy with detailed feedback. |
| **📊 Performance Dashboard** | Interactive Plotly charts: radar (category scores), trend lines, pace history (WPM), filler density, pause ratio — filterable by date range and category. |
| **🗺️ Learning Roadmap** | Personalized skill-gap analysis generates prioritized milestones with curated resources (articles, videos, courses, practice) and progress tracking. |
| **💬 Ask PrepWise (RAG)** | Retrieval-Augmented Q&A over 140-chunk interview knowledge base (FAISS + sentence-transformers), grounded answers with citations. |
| **🛡️ Governance & Guardrails** | PII redaction, prompt-injection detection, hallucination risk scoring, audit logging to SQLite — compliant-ready for enterprise. |
| **🎨 Dark-Theme Design System** | Custom `.pw-*` CSS tokens (colors, spacing, typography, components), floating assistant FAB, responsive layout. |
| **🔧 Dual Mode** | `DEMO_MODE=true` for offline development; `DEMO_MODE=false` for live IBM Watsonx/Orchestrate calls. |

---

## 🏗️ Tech Stack & Architecture

| Technology | Role / Purpose |
|------------|----------------|
| **Streamlit 1.45** | Reactive web UI framework, session state, multipage navigation |
| **IBM Watsonx.ai** | Foundation models (Granite, Mixtral) for evaluation, roadmap, RAG generation |
| **IBM Orchestrate** | Agent orchestration endpoint for multi-step reasoning (optional) |
| **faster-whisper / SpeechRecognition** | Speech-to-text (local fast model + Google Web Speech fallback) |
| **Browser SpeechSynthesis** | Text-to-speech via `st.components.v1.html` (no server audio deps) |
| **FAISS + sentence-transformers** | Vector index (140 chunks, `all-MiniLM-L6-v2`) for RAG retrieval |
| **SQLite (`data/prepwise.db`)** | Sessions, answers, evaluations, delivery metrics, audit logs, progress |
| **Plotly Express** | Interactive charts: radar, scatter, line, bar, heatmap |
| **pandas / numpy** | Data wrangling for analytics |
| **python-dotenv** | `.env` configuration management |

### Data Flow Diagram

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Browser   │────▶│   Streamlit UI   │────▶│  Session State  │
│  (Mic/FAB)  │     │  (app.py pages)  │     │  (interview_*)  │
└─────────────┘     └────────┬─────────┘     └────────┬────────┘
                             │                        │
              ┌──────────────┼──────────────┐         │
              ▼              ▼              ▼         ▼
       ┌────────────┐ ┌────────────┐ ┌────────────┐ ┌────────────┐
       │  Watsonx   │ │ Orchestrate│ │  FAISS     │ │  SQLite    │
       │  (LLM)     │ │  (Agent)   │ │  (RAG)     │ │  (Persist) │
       └────────────┘ └────────────┘ └────────────┘ └────────────┘
              │              │              │              │
              └──────────────┼──────────────┴──────────────┘
                             ▼
                    ┌──────────────────┐
                    │  Guardrails /    │
                    │  Governance      │
                    │  (PII, Injection,│
                    │   Hallucination) │
                    └──────────────────┘
```

---

## 📁 Project Structure

```
interview-trainer-agent/
├── app.py                      # Main entry: 11-page Streamlit app, session mgmt, navigation
├── requirements.txt            # Pinned dependencies (see below)
├── .env.example                # Configuration template (copy to .env)
├── README.md                   # This file
├── assets/
│   ├── style.css               # .pw-* design system (dark theme, tokens, components)
│   ├── homepage.png            # Landing page screenshot
│   ├── mock_interview.png      # Live interview screen
│   ├── evaluation_results.png  # Evaluation breakdown
│   ├── performance_dashboard.png # Analytics charts
│   ├── learning_roadmap.png    # Skill-gap roadmap
│   └── ask_prepwise.png        # RAG Q&A assistant
├── data/
│   ├── prepwise.db             # SQLite DB (auto-created, migrations run on startup)
│   ├── cleaned_interview_qa.csv# Seed corpus for RAG (140 Q&A pairs)
│   ├── faiss_index/            # Persisted FAISS vector index
│   │   ├── index.faiss
│   │   ├── metadata.json
│   │   └── corpus.sha256       # Rebuild trigger on corpus change
│   └── knowledge/              # Additional domain docs (optional)
└── src/                        # Core modules (all typed, docstringed)
    ├── __init__.py
    ├── analyzer.py             # AnswerEvaluator: Watsonx scoring + feedback
    ├── analytics.py            # Dashboard charts (radar, trend, pace, fillers, pauses)
    ├── database.py             # SQLiteManager: schema, CRUD, migrations, audit
    ├── delivery.py             # Speaking metrics (WPM, fillers, pauses, consistency)
    ├── governance.py           # GovernanceEngine: PII, injection, hallucination, audit
    ├── guardrails.py           # GuardrailsEngine: input/output validation pipeline
    ├── interview_agent.py      # OrchestrateAgentClient: multi-step agent calls
    ├── progress_tracker.py     # ProgressTracker: roadmap milestones, completion %
    ├── rag_engine.py           # RAGEngine: FAISS build/query, grounded generation
    ├── speech.py               # transcribe_audio_bytes() + TTS HTML component
    └── watsonx_client.py       # WatsonxClient: chat/completion, embeddings, health
```

---

## ⚙️ Setup, Configuration & Usage

### Prerequisites
- Python **3.11+** (tested on 3.11.9)
- IBM Cloud account with **Watsonx.ai** provisioned
- (Optional) **IBM Orchestrate** agent deployed for multi-step flows

### Installation

```bash
# Clone & enter
git clone <your-repo-url>
cd interview-trainer-agent

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Install Playwright for browser automation (optional, for screenshots)
playwright install chromium
```

### Configuration (`.env`)

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

| Variable | Required | Description / Where to Get It |
|----------|----------|-------------------------------|
| `WATSONX_API_KEY` | Yes (live) | IBM Cloud API key → [IBM Cloud Console → API Keys](https://cloud.ibm.com/iam/apikeys) |
| `WATSONX_PROJECT_ID` | Yes (live) | Watsonx project ID → [Watsonx Dashboard → Project Settings](https://dataplatform.cloud.ibm.com) |
| `WATSONX_URL` | No | Region endpoint (default: `https://us-south.ml.cloud.ibm.com`) |
| `ORCHESTRATE_AGENT_URL` | No | Orchestrate agent endpoint for multi-step reasoning |
| `ORCHESTRATE_API_KEY` | No | Separate key if Orchestrate uses different auth |
| `DEMO_MODE` | No | `true` = offline mock responses, `false` = live IBM calls (default: `true`) |
| `EMBEDDING_MODEL` | No | Sentence-transformers model (default: `all-MiniLM-L6-v2`) |
| `FAISS_INDEX_PATH` | No | Vector index directory (default: `data/faiss_index`) |
| `DATABASE_PATH` | No | SQLite file (default: `data/prepwise.db`) |

> **Never commit `.env`** — it’s in `.gitignore`. Secrets stay out of chat and version control.

### Running the App

```bash
# Demo mode (offline, no IBM credentials needed)
DEMO_MODE=true streamlit run app.py --server.port=8502

# Live mode (requires valid .env)
DEMO_MODE=false streamlit run app.py --server.port=8502
```

Open **http://localhost:8502** in your browser.

### Navigation (Sidebar + FAB)
- **Home** — Overview, quick stats, recent sessions
- **Mock Interview** — Configure role/category/difficulty → Live voice or typed
- **Evaluation Results** — Detailed scoring, feedback, delivery metrics per answer
- **Performance Dashboard** — Radar, trends, pace history, filler/pause analytics
- **Learning Roadmap** — Skill gaps → milestones → resources → progress tracking
- **Governance Audit** — PII, injection, hallucination logs with severity
- **Ask PrepWise** — RAG Q&A with citations (floating FAB deep-links here)
- **Settings** — Model selection, demo mode toggle, data export

---

## 📸 Screenshots

| Screen | Description |
|--------|-------------|
| ![Homepage](assets/homepage.png) | **Home** — Hero, quick stats cards, recent sessions table, feature cards |
| ![Mock Interview](assets/mock_interview.png) | **Mock Interview** — Role config, live audio recorder, "Transcribe / Type instead" inline buttons, follow-up flow |
| ![Evaluation Results](assets/evaluation_results.png) | **Evaluation Results** — Category scores (radar), per-answer breakdown, delivery metrics (WPM, fillers, pauses) |
| ![Performance Dashboard](assets/performance_dashboard.png) | **Performance Dashboard** — Interactive Plotly charts: radar, trend lines, pace history, filler density heatmap |
| ![Learning Roadmap](assets/learning_roadmap.png) | **Learning Roadmap** — Skill-gap analysis, prioritized milestones, curated resources, progress checkboxes |
| ![Ask PrepWise](assets/ask_prepwise.png) | **Ask PrepWise** — RAG chat interface, grounded answers with source citations, floating FAB entry point |

---

## 🔧 Core Modules Deep Dive

### `src/analyzer.py` — `AnswerEvaluator`
- **Models**: `granite-3-8b-instruct` (default), `mixtral-8x7b-instruct-v01`
- **Scores**: Relevance, Clarity, Depth, STAR, Technical Accuracy (0–10 each)
- **Output**: Structured `EvaluationResult` with `feedback`, `strengths`, `improvements`, `model_used`, `latency_ms`

### `src/rag_engine.py` — `RAGEngine`
- **Index**: FAISS `IndexFlatIP` over 140 chunks (`cleaned_interview_qa.csv`)
- **Embedder**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim)
- **Retrieval**: Top-k (default 4) cosine similarity
- **Generation**: Watsonx `granite-3-8b-instruct` with grounded prompt + citations

### `src/delivery.py` — Speaking Metrics
- **WPM**: Words per minute from transcript + duration
- **Fillers**: Regex detection (`um`, `uh`, `like`, `you know`, `so`, `actually`, `basically`, `literally`)
- **Pauses**: Silence segments > 0.5s via audio amplitude analysis
- **Consistency**: Rolling WPM variance across answer

### `src/governance.py` + `src/guardrails.py`
- **PII**: `presidio-analyzer` patterns (email, phone, SSN, credit card, IBM IDs)
- **Injection**: Heuristic + keyword detection (`ignore previous`, `system prompt`, `reveal instructions`)
- **Hallucination**: Self-consistency check (LLM judges own answer vs. retrieved context)
- **Audit Log**: Every request/response hashed, stored in `governance_audit` table

### `src/database.py` — `SQLiteManager`
- **Tables**: `interview_sessions`, `interview_answers`, `evaluations`, `delivery_metrics`, `governance_audit`, `roadmap_progress`, `user_preferences`
- **Migrations**: Auto-run on startup (adds `delivery_json` column if missing)
- **WAL Mode**: Enabled for concurrent reads

---

## 🧪 Testing & Quality

```bash
# Syntax check all Python files
python -m py_compile app.py src/*.py

# Type hints validated via docstrings (no mypy config yet)
# Run with DEMO_MODE=true for integration smoke test
DEMO_MODE=true python -c "import app; print('Import OK')"
```

> No formal test suite yet — contributions welcome!

---

## 🚀 Deployment Notes

### Streamlit Community Cloud / Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
ENV DEMO_MODE=false
EXPOSE 8502
CMD ["streamlit", "run", "app.py", "--server.port=8502", "--server.headless=true"]
```

### IBM Cloud Code Engine / OpenShift
- Build as container image
- Mount secrets for `WATSONX_API_KEY`, `WATSONX_PROJECT_ID`
- Set `DEMO_MODE=false`
- Enable ingress on port 8502

### Environment Parity
| Env | `DEMO_MODE` | IBM Calls | Use Case |
|-----|-------------|-----------|----------|
| Local Dev | `true` | ❌ | UI iteration, offline demo |
| Staging | `false` | ✅ | Integration test |
| Production | `false` | ✅ | Live users |

---

## 🛣️ Roadmap / Future Enhancements

- [ ] **Multi-user auth** (IBM App ID / OAuth)
- [ ] **Export to PDF** (reportlab / weasyprint)
- [ ] **Video interview** (WebRTC + MediaRecorder)
- [ ] **Custom question packs** (JSON import/export)
- [ ] **Team/org dashboards** (aggregated analytics)
- [ ] **CI/CD pipeline** (GitHub Actions + container scan)
- [ ] **Formal test suite** (pytest + Playwright E2E)

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feat/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feat/amazing-feature`)
5. Open a Pull Request

> Please run `python -m py_compile app.py src/*.py` before committing.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- **IBM Watsonx.ai** — Foundation models & enterprise AI platform
- **IBM Orchestrate** — Agent orchestration framework
- **Streamlit** — Rapid data app framework
- **FAISS** — Efficient similarity search (Meta Research)
- **sentence-transformers** — Embedding models (UKPLab)
- **Plotly** — Interactive visualizations
- **faster-whisper** — Local STT (Guillaume Klein)

---

*Built with ❤️ for interview candidates everywhere. Good luck on your next interview!*