from __future__ import annotations

from functools import lru_cache
from typing import List

from fastapi import Depends, FastAPI, HTTPException, status

from app.clients.openai_client import OpenAIClient
from app.core.config import Settings, get_settings
from app.schemas.synonyms import SynonymItem, SynonymRequest, SynonymResponse
from app.services.synonyms import SynonymScore, SynonymService

app = FastAPI(
    title="Popp Synonym Service",
    description=(
        "Simple API that generates synonyms for a given word using an OpenAI-powered pipeline."
    ),
    version="0.1.0",
)


@lru_cache()
def _cached_service(settings: Settings) -> SynonymService:
    """Create the synonym service with cached OpenAI client."""
    client = OpenAIClient(settings)
    return SynonymService(client, max_synonyms=settings.max_synonym_count)


def get_synonym_service(settings: Settings = Depends(get_settings)) -> SynonymService:
    """FastAPI dependency that returns the synonym service or raises if misconfigured."""
    if not settings.has_openai_credentials:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="OpenAI API key is not configured.",
        )
    try:
        return _cached_service(settings)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Return a simple health indicator for orchestrators."""
    return {"status": "ok"}


@app.post("/synonyms", response_model=SynonymResponse, tags=["synonyms"])
def generate_synonyms(
    payload: SynonymRequest,
    service: SynonymService = Depends(get_synonym_service),
    settings: Settings = Depends(get_settings),
) -> SynonymResponse:
    """Generate synonyms for the provided word."""
    desired_count = payload.count or settings.default_synonym_count
    try:
        scored_synonyms = service.generate(payload.word, desired_count)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return SynonymResponse(
        word=payload.word,
        synonyms=_to_response_items(scored_synonyms),
    )


def _to_response_items(scored_synonyms: List[SynonymScore]) -> List[SynonymItem]:
    """Convert internal scores to response objects."""
    return [
        SynonymItem(synonym=item.synonym, similarity=round(item.similarity, 6))
        for item in scored_synonyms
    ]


__all__ = ["app"]

