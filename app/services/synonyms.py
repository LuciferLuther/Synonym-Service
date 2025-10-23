"""Synonym generation domain service."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence

from app.clients.openai_client import SynonymModelClient


@dataclass
class SynonymScore:
    """Represents a synonym candidate and its similarity score."""

    synonym: str
    similarity: float


class SynonymService:
    """Coordinates synonym generation and ranking."""

    def __init__(
        self,
        client: SynonymModelClient,
        *,
        max_synonyms: int,
        oversample_factor: float = 1.8,
    ) -> None:
        if max_synonyms <= 0:
            raise ValueError("max_synonyms must be positive.")
        if oversample_factor < 1.0:
            raise ValueError("oversample_factor must be >= 1.")

        self._client = client
        self._max_synonyms = max_synonyms
        self._oversample_factor = oversample_factor

    def generate(self, word: str, desired_count: int) -> List[SynonymScore]:
        """Generate and rank synonyms for *word*."""
        normalized_word = word.strip()
        if not normalized_word:
            raise ValueError("word must be a non-empty string.")
        if desired_count <= 0:
            raise ValueError("desired_count must be positive.")
        if desired_count > self._max_synonyms:
            raise ValueError(f"desired_count cannot exceed {self._max_synonyms}.")

        raw_candidates = self._client.generate_synonym_candidates(
            normalized_word, self._oversampled_size(desired_count)
        )
        unique_candidates = _dedupe_candidates(normalized_word, raw_candidates)
        if not unique_candidates:
            return []

        embeddings = self._client.embed_texts([normalized_word, *unique_candidates])
        if len(embeddings) != len(unique_candidates) + 1:
            raise RuntimeError("Embedding response size mismatch.")

        origin_vector = embeddings[0]
        synonym_vectors = embeddings[1:]

        scored = []
        for candidate, vector in zip(unique_candidates, synonym_vectors):
            similarity = _cosine_similarity(origin_vector, vector)
            scored.append(SynonymScore(synonym=candidate, similarity=similarity))

        scored.sort(key=lambda item: item.similarity, reverse=True)
        return scored[:desired_count]

    def _oversampled_size(self, desired_count: int) -> int:
        """Return the number of candidates to request from the LLM."""
        return max(desired_count, int(math.ceil(desired_count * self._oversample_factor)))


def _dedupe_candidates(origin: str, candidates: Iterable[str]) -> List[str]:
    """Remove duplicates and entries equal to the origin word (case-insensitive)."""
    seen = set()
    origin_lower = origin.lower()
    unique: List[str] = []
    for candidate in candidates:
        normalized = candidate.strip()
        if not normalized:
            continue
        lower = normalized.lower()
        if lower == origin_lower:
            continue
        if lower in seen:
            continue
        seen.add(lower)
        unique.append(normalized)
    return unique


def _cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)

