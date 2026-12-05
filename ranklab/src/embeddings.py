"""Text embeddings for users and jobs.

* ``sbert`` (default): sentence-transformers ``all-MiniLM-L6-v2`` (384-d, real sentence embeddings).
* ``lsa``: TF-IDF + TruncatedSVD (64-d). Offline, deterministic, fast - used by unit tests / CI smoke run.

Embeddings are L2-normalised so a dot product is the cosine similarity. Results are cached on disk
keyed by a hash of (backend, model, texts).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def job_text(row) -> str:
    return f"{row.title}. {row.description}".replace("_", " ")


def user_text(row) -> str:
    return f"{row.headline}. Skills: {', '.join(row.skills)}. Based in {row.city}.".replace("_", " ")


def _normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def embed_texts(texts: list[str], backend: str = "sbert", model_name: str = SBERT_MODEL, dim: int = 64) -> np.ndarray:
    if backend == "sbert":
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        return _normalize(model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True))
    if backend == "lsa":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        tfidf = TfidfVectorizer(sublinear_tf=True, min_df=1).fit_transform(texts)
        k = max(2, min(dim, tfidf.shape[1] - 1, tfidf.shape[0] - 1))
        return _normalize(TruncatedSVD(k, random_state=0).fit_transform(tfidf))
    raise ValueError(f"unknown embedding backend: {backend}")


def build_embeddings(
    users: pd.DataFrame, jobs: pd.DataFrame, backend: str = "sbert", cache_dir: str | Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (user_emb, job_emb), row-aligned with the given frames."""
    u_txt = [user_text(r) for r in users.itertuples()]
    j_txt = [job_text(r) for r in jobs.itertuples()]
    key = hashlib.sha1("\x1f".join([backend, SBERT_MODEL, *u_txt, *j_txt]).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"emb_{backend}_{key}.npz" if cache_dir else None
    if path is not None and path.exists():
        z = np.load(path)
        return z["users"], z["jobs"]
    both = embed_texts(u_txt + j_txt, backend)
    u_emb, j_emb = both[: len(u_txt)], both[len(u_txt):]
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, users=u_emb, jobs=j_emb)
    return u_emb, j_emb
