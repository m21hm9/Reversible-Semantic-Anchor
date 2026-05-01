"""Utilities for semantic embeddings and drift monitoring.

This module provides:
- A SemanticHandler class built on sentence-transformers.
- Cosine similarity computation for semantic drift monitoring.
- A helper to convert PyTorch tensors into NumPy arrays for storage.
"""

from __future__ import annotations

from typing import Iterable, List, Sequence, Union

import numpy as np
from sentence_transformers import SentenceTransformer


VectorLike = Union[np.ndarray, Sequence[float]]


def tensor_to_numpy(value: object) -> np.ndarray:
    """Convert a PyTorch tensor (or array-like) into a NumPy array.

    This is useful when storing embedding vectors in a LangGraph state
    where NumPy arrays are easier to serialize/handle than tensors.
    """
    if isinstance(value, np.ndarray):
        return value

    # Lazy torch check so this module can still be imported in environments
    # where torch is not installed but this helper is not used.
    try:
        import torch
    except ImportError:
        torch = None

    if torch is not None and isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()

    return np.asarray(value)


def cosine_similarity(vec_a: VectorLike, vec_b: VectorLike) -> float:
    """Compute cosine similarity between two vectors.

    Returns:
        A float in [-1, 1]. Higher values indicate stronger semantic alignment.
    """
    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)

    if a.size == 0 or b.size == 0:
        raise ValueError("Vectors must be non-empty.")
    if a.shape != b.shape:
        raise ValueError(
            f"Vector shape mismatch: {a.shape} vs {b.shape}. "
            "Cosine similarity requires equal-length vectors."
        )

    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        raise ValueError("Cosine similarity is undefined for zero-norm vectors.")

    return float(np.dot(a, b) / denom)


class SemanticHandler:
    """Handle text embedding generation with sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)

    def encode_text(
        self,
        text: str,
        normalize: bool = True,
        as_numpy: bool = True,
    ) -> Union[np.ndarray, "torch.Tensor"]:
        """Encode a single text string into an embedding vector."""
        embedding = self.model.encode(
            text,
            convert_to_numpy=as_numpy,
            normalize_embeddings=normalize,
        )
        return tensor_to_numpy(embedding) if as_numpy else embedding

    def encode_batch(
        self,
        texts: Iterable[str],
        normalize: bool = True,
        as_numpy: bool = True,
    ) -> Union[np.ndarray, "torch.Tensor"]:
        """Encode a batch of text strings into embedding vectors."""
        batch: List[str] = list(texts)
        embeddings = self.model.encode(
            batch,
            convert_to_numpy=as_numpy,
            normalize_embeddings=normalize,
        )
        return tensor_to_numpy(embeddings) if as_numpy else embeddings

    def semantic_drift_score(
        self,
        old_text: str,
        new_text: str,
        normalize: bool = True,
    ) -> float:
        """Compute semantic similarity between two texts as a drift signal.

        Higher similarity => lower semantic drift.
        """
        old_vec = self.encode_text(old_text, normalize=normalize, as_numpy=True)
        new_vec = self.encode_text(new_text, normalize=normalize, as_numpy=True)
        return cosine_similarity(old_vec, new_vec)
