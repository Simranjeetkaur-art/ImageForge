import numpy as np
from typing import List


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a batch of vectors. Shape: (N, D) or (D,)."""
    if vectors.ndim == 1:
        norm = np.linalg.norm(vectors)
        return vectors / (norm + 1e-10)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / (norms + 1e-10)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(np.dot(a, b))


def batch_cosine_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between one query and N corpus vectors.
    query: (D,) or (1, D)
    corpus: (N, D)
    Returns: (N,) similarities
    """
    if query.ndim == 1:
        query = query.reshape(1, -1)
    query = l2_normalize(query)
    corpus = l2_normalize(corpus)
    return (corpus @ query.T).flatten()


def serialize_vector(vector: np.ndarray) -> bytes:
    """Serialize numpy float32 array to bytes for storage."""
    return vector.astype("float32").tobytes()


def deserialize_vector(data: bytes, dimension: int) -> np.ndarray:
    """Deserialize bytes back to numpy float32 array."""
    return np.frombuffer(data, dtype="float32").reshape(dimension)
