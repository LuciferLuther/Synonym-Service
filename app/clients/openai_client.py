"""OpenAI client wrapper used by the synonym service."""

from __future__ import annotations

import json
import re
from typing import List, Protocol, Sequence

from openai import OpenAI

from app.core.config import Settings


class SynonymModelClient(Protocol):
    """Protocol for synonym generation and embedding providers."""

    def generate_synonym_candidates(self, word: str, count: int) -> List[str]:
        """Return a list of raw synonym candidates for the given word."""

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Return vector embeddings for each item in *texts*."""


class OpenAIClient:
    """Concrete SynonymModelClient powered by OpenAI APIs."""

    def __init__(self, settings: Settings) -> None:
        if not settings.has_openai_credentials:
            raise ValueError("OPENAI_API_KEY must be set to use the OpenAI client.")

        self._client = OpenAI(api_key=settings.openai_api_key)
        self._chat_model = settings.openai_model
        self._embedding_model = settings.openai_embedding_model
        self._timeout = settings.request_timeout_seconds

    def generate_synonym_candidates(self, word: str, count: int) -> List[str]:
        """Use the chat completion API to request synonym candidates."""
        response = self._client.chat.completions.create(
            model=self._chat_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert English lexicographer. "
                        "You generate concise synonym lists without explanations."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "Provide {count} synonyms for the word '{word}'. "
                        "Respond using JSON with a top-level key 'synonyms' containing a list of strings. "
                        "Exclude antonyms or phrases."
                    ).format(word=word, count=count),
                },
            ],
            temperature=0.2,
            timeout=self._timeout,
        )
        raw_content = response.choices[0].message.content or ""
        return _extract_synonyms(raw_content)

    def embed_texts(self, texts: Sequence[str]) -> List[List[float]]:
        """Use the embedding API to obtain vector representations."""
        response = self._client.embeddings.create(
            model=self._embedding_model, input=list(texts), timeout=self._timeout
        )
        return [data.embedding for data in response.data]


def _extract_synonyms(raw_response: str) -> List[str]:
    """Parse synonyms from the LLM response, accepting best-effort fallbacks."""
    raw_response = raw_response.strip()
    if not raw_response:
        return []

    # Primary: expect JSON payload.
    try:
        payload = json.loads(raw_response)
        if isinstance(payload, dict):
            synonyms = payload.get("synonyms")
        else:
            synonyms = payload

        if isinstance(synonyms, list):
            return [str(item).strip() for item in synonyms if str(item).strip()]
    except json.JSONDecodeError:
        pass

    # Secondary: look for JSON-like array within the response.
    json_like = re.search(r"\[(.*?)\]", raw_response, flags=re.DOTALL)
    if json_like:
        try:
            array = json.loads(f"[{json_like.group(1)}]")
            if isinstance(array, list):
                return [str(item).strip() for item in array if str(item).strip()]
        except json.JSONDecodeError:
            pass

    # Tertiary: split on common delimiters.
    parts = re.split(r"[,\n;]+", raw_response)
    return [part.strip() for part in parts if part.strip()]

