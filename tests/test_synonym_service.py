from __future__ import annotations

import math

import pytest

from app.services.synonyms import SynonymService


class FakeSynonymClient:
    """Test double that mimics the SynonymModelClient interface."""

    def __init__(self) -> None:
        self.requested_count: int | None = None

    def generate_synonym_candidates(self, word: str, count: int):
        self.requested_count = count
        return ["swift", "rapid", "speedy", "brisk", "quick"]

    def embed_texts(self, texts):
        vectors = []
        for text in texts:
            vectors.append(_vector_for(text))
        return vectors


def _vector_for(text: str):
    basis = {
        "swift": (1.0, 0.5),
        "rapid": (0.9, 0.4),
        "speedy": (0.95, 0.45),
        "brisk": (0.7, 0.8),
        "quick": (0.92, 0.44),
    }
    vec = basis.get(text.lower(), (0.1, 0.1))
    return list(vec)


def _cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def test_generate_returns_ranked_synonyms():
    client = FakeSynonymClient()
    service = SynonymService(client, max_synonyms=10, oversample_factor=1.0)

    result = service.generate("swift", 3)

    assert len(result) == 3
    similarities = [item.similarity for item in result]
    assert similarities == sorted(similarities, reverse=True)
    origin_vector = _vector_for("swift")
    candidate_pool = [word for word in ["swift", "rapid", "speedy", "brisk", "quick"] if word != "swift"]
    expected_top = max(
        candidate_pool,
        key=lambda candidate: _cosine(origin_vector, _vector_for(candidate)),
    )
    assert result[0].synonym == expected_top
    assert result[0].similarity == pytest.approx(
        _cosine(origin_vector, _vector_for(expected_top)), abs=1e-6
    )


def test_generate_respects_maximum_and_oversampling():
    client = FakeSynonymClient()
    service = SynonymService(client, max_synonyms=10, oversample_factor=2.0)

    result = service.generate("swift", 4)

    assert len(result) == 4
    assert client.requested_count == 8


@pytest.mark.parametrize(
    "word,count,expected_error",
    [
        ("", 5, "word must be a non-empty string."),
        ("fast", 0, "desired_count must be positive."),
        ("fast", 20, "desired_count cannot exceed 10."),
    ],
)
def test_generate_validates_input(word, count, expected_error):
    client = FakeSynonymClient()
    service = SynonymService(client, max_synonyms=10, oversample_factor=1.5)

    with pytest.raises(ValueError) as exc:
        service.generate(word, count)

    assert expected_error in str(exc.value)
