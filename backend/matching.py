import numpy as np

import database as db

EMBEDDING_DIM = 512  # ArcFace/InsightFace buffalo_l -> 512. Confirm with Member 1.


def to_vector(embedding) -> np.ndarray:
    """Validate a list/array and return a float32 vector. Raises ValueError."""
    if embedding is None:
        raise ValueError("Embedding is missing.")
    try:
        vec = np.asarray(embedding, dtype=np.float32).flatten()
    except (TypeError, ValueError):
        raise ValueError("Embedding must be a list of numbers.")
    if vec.size == 0:
        raise ValueError("Embedding is empty.")
    if vec.size != EMBEDDING_DIM:
        raise ValueError(f"Embedding has {vec.size} dimensions, expected {EMBEDDING_DIM}.")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Embedding contains NaN or infinite values.")
    if np.linalg.norm(vec) == 0:
        raise ValueError("Embedding is all zeros.")
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    # cos = (a . b) / (|a| * |b|)   -> range -1..1, higher = more similar faces
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def top_matches(query: np.ndarray, k: int = 3):
    """Returns (matches, skipped_invalid_count). Matches sorted best-first."""
    scored, skipped = [], 0
    for rec in db.get_all_with_embeddings():
        stored = db.blob_to_embedding(rec["embedding"])
        if stored.size != query.size or not np.all(np.isfinite(stored)) or np.linalg.norm(stored) == 0:
            skipped += 1
            continue
        scored.append((cosine_similarity(query, stored), rec))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k], skipped