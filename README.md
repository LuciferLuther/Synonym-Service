# Synonym Service

A small FastAPI application that generates synonyms for a word using OpenAI models. The API
returns up to 10 synonyms ranked by cosine similarity to the input word, computed via OpenAI
embeddings.

## Features

- REST endpoint `POST /synonyms` that accepts a word and optional synonym count.
- Uses OpenAI chat completions to suggest candidate synonyms.
- Ranks the synonyms by similarity with OpenAI embeddings.
- Includes a simple health check at `GET /health`.
- Test coverage for the ranking pipeline with dependency injection.

## Getting Started

### Prerequisites

- Python 3.11+
- An OpenAI API key with access to the configured models

### Installation

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration

Set the required environment variables before starting the server:

| Variable | Description | Default |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI API key (required) | _none_ |
| `OPENAI_MODEL` | Chat model used for synonym generation | `gpt-4o-mini` |
| `OPENAI_EMBEDDING_MODEL` | Embedding model used for similarity scoring | `text-embedding-3-small` |
| `DEFAULT_SYNONYM_COUNT` | Default number of synonyms when the client omits `count` | `10` |
| `MAX_SYNONYM_COUNT` | Maximum allowed synonyms per request | `15` |
| `OPENAI_REQUEST_TIMEOUT` | Timeout (seconds) for OpenAI API calls | `15.0` |

Example (Unix shell):

```bash
export OPENAI_API_KEY=sk-your-key
export OPENAI_MODEL=gpt-4o-mini
export OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

### Running the API

```bash
uvicorn app.main:app --reload
```

### Example Request

```bash
curl -X POST http://localhost:8000/synonyms \
  -H "Content-Type: application/json" \
  -d '{"word": "happy"}'
```

Example response:

```json
{
  "word": "happy",
  "synonyms": [
    {"synonym": "joyful", "similarity": 0.63495},
    {"synonym": "contented", "similarity": 0.646358},
    {"synonym": "cheerful", "similarity": 0.599829}
  ]
}
```

### Running Tests

```bash
pytest
```

Make sure to invoke `pytest` from the project root (not inside the `tests/` directory) so that
Python can resolve the `app` package. You can also run `python -m pytest` if you prefer.

### Production polish ideas

- Add CI (GitHub Actions) to run `pytest` on every push so the embedding logic stays correct.
- Capture telemetry (basic logging, request ids, error tracking) to trace OpenAI calls in production.
- Add request rate limiting or caching to stay within API quotas.
- Parameterize models in config so you can switch between cheaper/faster OpenAI deployments easily.

## Notes for Reviewers

- The application never logs or persists the API key. Provide it via environment variables.
- The LLM prompt is intentionally strict about output format; the parser includes fallbacks for
  resiliency.
- The service oversamples synonym candidates and re-ranks them with embeddings to ensure semantic
  ordering.
- Dependency injection allows the synonym service to be tested without real OpenAI calls.
