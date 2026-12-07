"""
rag_engine.py — RAG Pipeline for PrepWise AI
Handles document loading, FAISS index building/loading, retrieval, and prompt augmentation.
"""

import os

# Tell `transformers` (pulled in by sentence-transformers) to skip all TF/Keras
# code paths before any sentence_transformers import occurs.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import hashlib
import pickle
import logging

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------
_index = None
_chunks: list[str] = []
_model = None

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
_CSV_PATH = os.path.join(_DATA_DIR, "cleaned_interview_qa.csv")
_INDEX_DIR = os.path.join(_DATA_DIR, "faiss_index")
_INDEX_PATH = os.path.join(_INDEX_DIR, "index.faiss")
_CHUNKS_PATH = os.path.join(_INDEX_DIR, "chunks.pkl")
_SIGNATURE_PATH = os.path.join(_INDEX_DIR, "corpus.sha256")
_KNOWLEDGE_DIR = os.path.join(_DATA_DIR, "knowledge")


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def _load_qa_documents() -> list[str]:
    """Read the Q&A CSV and format each row as a text chunk.

    Returns an empty list if the CSV is missing or contains no rows.
    """
    try:
        import pandas as pd  # deferred import — pandas is heavy
    except ImportError:
        logger.error("pandas is not installed; cannot load documents.")
        return []

    if not os.path.exists(_CSV_PATH):
        logger.warning("CSV not found at %s — returning empty corpus.", _CSV_PATH)
        return []

    try:
        df = pd.read_csv(_CSV_PATH)
    except Exception as exc:
        logger.error("Failed to read CSV: %s", exc)
        return []

    required_cols = {"role", "difficulty", "question", "ideal_answer", "topic", "source"}
    if not required_cols.issubset(df.columns):
        logger.warning("CSV is missing required columns; found: %s", list(df.columns))
        return []

    df = df.dropna(subset=["question", "ideal_answer"])
    if df.empty:
        logger.warning("CSV has no valid rows after dropping NaN questions/answers.")
        return []

    chunks = []
    for _, row in df.iterrows():
        chunk = (
            f"Q: {row['question']}\n"
            f"A: {row['ideal_answer']}\n"
            f"Role: {row['role']} | Topic: {row['topic']} | Difficulty: {row['difficulty']}"
        )
        chunks.append(chunk)

    logger.info("Loaded %d document chunks from CSV.", len(chunks))
    return chunks


def load_knowledge_documents() -> list[str]:
    """Read every CSV in data/knowledge and format each row as a text chunk.

    These are the reference tables (answer scoring rubric, learning resources,
    role competency map).  Each chunk is prefixed with its file's readable name
    so retrieved context shows which standard a statement came from.

    Returns an empty list if the directory or its files are missing.
    """
    try:
        import pandas as pd  # deferred import — pandas is heavy
    except ImportError:
        logger.error("pandas is not installed; cannot load knowledge documents.")
        return []

    if not os.path.isdir(_KNOWLEDGE_DIR):
        logger.warning("Knowledge directory not found at %s — skipping.", _KNOWLEDGE_DIR)
        return []

    chunks: list[str] = []
    for name in sorted(os.listdir(_KNOWLEDGE_DIR)):
        if not name.lower().endswith(".csv"):
            continue

        try:
            df = pd.read_csv(os.path.join(_KNOWLEDGE_DIR, name))
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to read knowledge file %s: %s", name, exc)
            continue

        if df.empty:
            continue

        label = os.path.splitext(name)[0].replace("_", " ").title()
        for _, row in df.iterrows():
            fields = [
                f"{col}: {row[col]}"
                for col in df.columns
                if pd.notna(row[col]) and str(row[col]).strip()
            ]
            if fields:
                chunks.append(f"Standard: {label}\n" + "\n".join(fields))

    logger.info("Loaded %d knowledge chunks from %s.", len(chunks), _KNOWLEDGE_DIR)
    return chunks


def load_documents() -> list[str]:
    """Return the whole corpus: Q&A rows first, then the knowledge tables."""
    return _load_qa_documents() + load_knowledge_documents()


def _corpus_signature(chunks: list[str]) -> str:
    """SHA-256 over the chunk texts — changes whenever the corpus changes."""
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _write_signature(chunks: list[str]) -> None:
    """Persist the corpus signature next to the index it belongs to."""
    os.makedirs(_INDEX_DIR, exist_ok=True)
    with open(_SIGNATURE_PATH, "w", encoding="utf-8") as fh:
        fh.write(_corpus_signature(chunks))


def _read_signature() -> str:
    """Return the stored corpus signature, or "" when there is none."""
    try:
        with open(_SIGNATURE_PATH, "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


# ---------------------------------------------------------------------------
# Index building and persistence
# ---------------------------------------------------------------------------

def build_index(chunks: list[str]) -> None:
    """Encode *chunks* with SentenceTransformer and build a FAISS IndexFlatIP.

    Saves the index and chunk list to data/faiss_index/.
    Raises RuntimeError if faiss or sentence_transformers are unavailable.
    """
    global _index, _chunks, _model

    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "faiss-cpu and sentence-transformers must be installed to build the index."
        ) from exc

    logger.info("Encoding %d chunks with all-MiniLM-L6-v2 …", len(chunks))
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = _model.encode(chunks, show_progress_bar=False, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)

    # L2-normalize so that inner product == cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)  # avoid division by zero
    embeddings = embeddings / norms

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    os.makedirs(_INDEX_DIR, exist_ok=True)
    faiss.write_index(index, _INDEX_PATH)
    with open(_CHUNKS_PATH, "wb") as fh:
        pickle.dump(chunks, fh)
    _write_signature(chunks)

    _index = index
    _chunks = chunks
    logger.info("FAISS index built (%d vectors, dim=%d) and saved to %s.", len(chunks), dim, _INDEX_DIR)


# ---------------------------------------------------------------------------
# Index loading
# ---------------------------------------------------------------------------

def load_index() -> None:
    """Load a previously persisted FAISS index and chunk list from disk.

    Updates module-level cache in place.
    Raises FileNotFoundError if either file is missing.
    """
    global _index, _chunks

    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError("faiss-cpu must be installed to load the index.") from exc

    if not os.path.exists(_INDEX_PATH) or not os.path.exists(_CHUNKS_PATH):
        raise FileNotFoundError(
            f"Index files not found in {_INDEX_DIR}. Run build_index() first."
        )

    _index = faiss.read_index(_INDEX_PATH)
    with open(_CHUNKS_PATH, "rb") as fh:
        _chunks = pickle.load(fh)

    logger.info("FAISS index loaded from disk (%d vectors).", _index.ntotal)


# ---------------------------------------------------------------------------
# Initialization (lazy, cached)
# ---------------------------------------------------------------------------

def init_rag() -> None:
    """Initialize the RAG pipeline.

    Loads the persisted index when it matches the current corpus (the Q&A CSV
    plus every file in data/knowledge); rebuilds it when the corpus has changed
    since the index was written.  Subsequent calls are no-ops.
    """
    global _index, _chunks, _model

    if _index is not None:
        return  # already initialized

    chunks = load_documents()
    if not chunks:
        logger.warning("No documents loaded; RAG pipeline will return empty context.")
        return

    have_index = os.path.exists(_INDEX_PATH) and os.path.exists(_CHUNKS_PATH)
    if have_index and _read_signature() == _corpus_signature(chunks):
        logger.info("Loading existing FAISS index from %s …", _INDEX_DIR)
        load_index()
        # The embedding model is intentionally NOT loaded here. It imports torch
        # (~10s on Windows) and is only needed when a query is actually encoded,
        # so it is created lazily on the first retrieve_context() call.
        return

    logger.info("Corpus changed or no index on disk — building the FAISS index …")
    try:
        build_index(chunks)
    except Exception as exc:  # noqa: BLE001
        logger.error("Index rebuild failed: %s", exc)
        if have_index:
            logger.warning("Using the existing index; the corpus may be stale.")
            load_index()


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def _ensure_model() -> bool:
    """Load the SentenceTransformer on first use. Returns False if unavailable.

    Deferring this keeps app startup fast: importing torch/transformers and
    loading all-MiniLM-L6-v2 costs several seconds and is only needed once a
    query is actually encoded.
    """
    global _model

    if _model is not None:
        return True
    try:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        logger.info("SentenceTransformer model loaded (all-MiniLM-L6-v2).")
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("sentence-transformers unavailable (%s); retrieval disabled.", exc)
        return False


def retrieve_context(query: str, role: str = None, top_k: int = 5) -> list[str]:
    """Retrieve the most relevant Q&A chunks for *query*.

    Parameters
    ----------
    query:  Natural-language search query.
    role:   Optional role name for post-retrieval filtering (e.g. "Software Engineer").
            When supplied, results not containing the role string are removed first;
            if that leaves fewer than top_k results the unfiltered pool is used as a
            fallback so the caller always receives a useful answer.
    top_k:  Maximum number of chunks to return.

    Returns an empty list (never raises) if the index is not available.
    """
    if _index is None or not _chunks:
        return []
    if _model is None and not _ensure_model():
        return []

    try:
        import faiss  # noqa: F401 — ensure library available

        query_vec = _model.encode([query], convert_to_numpy=True).astype(np.float32)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        # Retrieve more candidates if role filtering is requested
        fetch_k = top_k * 3 if role else top_k
        fetch_k = min(fetch_k, len(_chunks))

        _scores, indices = _index.search(query_vec, fetch_k)
        candidates = [_chunks[i] for i in indices[0] if i != -1]

        if role:
            filtered = [c for c in candidates if role.lower() in c.lower()]
            if len(filtered) >= top_k:
                return filtered[:top_k]
            # Fallback: pad with unfiltered results not already in filtered
            filtered_set = set(filtered)
            extras = [c for c in candidates if c not in filtered_set]
            return (filtered + extras)[:top_k]

        return candidates[:top_k]

    except Exception as exc:
        logger.error("retrieve_context failed: %s", exc)
        return []


# ---------------------------------------------------------------------------
# Prompt augmentation
# ---------------------------------------------------------------------------

def augment_prompt(base_prompt: str, context_chunks: list[str]) -> str:
    """Prepend a numbered Retrieved Context block to *base_prompt*.

    If *context_chunks* is empty the prompt is returned unchanged so callers
    do not need to guard against an empty list.
    """
    if not context_chunks:
        return base_prompt

    lines = ["### Retrieved Context"]
    for i, chunk in enumerate(context_chunks, start=1):
        lines.append(f"[{i}] {chunk}")

    context_block = "\n".join(lines)
    return f"{context_block}\n\n{base_prompt}"
