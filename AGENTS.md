# Project: mem0-graph

## Package manager
Always use **uv** instead of pip.

```bash
# Create virtualenv (Python 3.12 required — spaCy not compatible with 3.13+)
uv venv --python 3.12
uv pip install -r requirements.txt

# Or run directly
uv run main.py fetch
uv run main.py serve

# Add a new dependency
uv pip install <package>
# then update requirements.txt manually
```

## Setup

```bash
cp .env.example .env
# edit .env with your MEM0_API_KEY and MEM0_DEFAULT_USER

# Install a spaCy model via uv (spacy download needs pip which uv venvs omit)
# lg recommended — better NER and noun chunk coverage
uv pip install "en-core-web-lg @ https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl"
# sm fallback if disk space is limited
# uv pip install "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

# Fetch data from mem0 and extract entities
uv run main.py fetch

# Serve the graph at http://localhost:8080
uv run main.py serve
```

## Commands

| Command | Description |
|---|---|
| `uv run main.py fetch` | Pull memories from mem0, run spaCy NER + dependency parsing, save `graph.json` |
| `uv run main.py fetch --user USER_ID` | Same, filtered to one user (overrides `.env`) |
| `uv run main.py serve` | Serve `graph.html` + `/api/graph` at port 8080 |
| `uv run main.py serve --port 9090` | Custom port |

## Stack

- **mem0 API** — `GET /v1/entities/` + `POST /v2/memories/`
- **spaCy** — three extraction passes: NER (PERSON, ORG, GPE, LOC, PRODUCT, EVENT…) + noun chunks (concepts) + adjectival complements (attributes); dependency parsing for SVO relations + co-occurrence fallback
- **Flask** — minimal HTTP server for the HTML + `/api/graph` endpoint
- **D3.js** — force-directed graph in the browser
