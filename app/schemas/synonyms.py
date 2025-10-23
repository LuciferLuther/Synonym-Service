"""Pydantic models representing the synonym API payloads."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class SynonymRequest(BaseModel):
    """Payload for requesting synonyms."""

    word: str = Field(..., description="The target word to generate synonyms for.")
    count: int | None = Field(
        None,
        ge=1,
        description="Optional number of synonyms to return; defaults to service configuration.",
    )


class SynonymItem(BaseModel):
    """Individual synonym with similarity metadata."""

    synonym: str = Field(..., description="The synonym candidate.")
    similarity: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Cosine similarity between the synonym and the original word.",
    )


class SynonymResponse(BaseModel):
    """Response body containing ranked synonyms."""

    word: str = Field(..., description="The original input word.")
    synonyms: List[SynonymItem] = Field(
        default_factory=list, description="Synonyms ordered from most to least similar."
    )

