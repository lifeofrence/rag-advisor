# Miva Academic Advising RAG Chatbot

A working prototype of a Retrieval-Augmented Generation chatbot for academic advising. It answers **only** from official PDFs placed in `documents/`, shows the source file and page, and refuses (and refers the student to a human adviser) when retrieved evidence is below a configurable similarity threshold.

No university documents are bundled and no policy content is invented in this repository.

## Contents

- [Features](#features)
- [Project layout](#project-layout)
- [Requirements](#requirements)
- [Setup](#setup)
- [Configuration](#configuration)
- [Ingest documents](#ingest-documents)
- [Run the app](#run-the-app)
- [API](#api)
- [Logging](#logging)
- [Evaluation](#evaluation)
- [Tests](#tests)
- [Docker](#docker)
- [Accuracy assumptions and limitations](#accuracy-assumptions-and-limitations)
- [Troubleshooting](#troubleshooting)

## Features

- PDF ingestion with page-preserving text extraction (`pypdf`).
- Word chunks (`CHUNK_WORDS=300`, `OVERLAP=50`) with deterministic chunk IDs.
- Persistent ChromaDB collection using cosine distance.
- `sentence-transformers` embeddings (default `all-MiniLM-L6-v2`, configurable).
- Hard refusal **before** the LLM call when the best similarity is below `THRESHOLD`.
- Swappable LLM adapter: Gemini or any OpenAI-compatible endpoint, temperature `0`.
- Deterministic source/page footer on every grounded answer, plus structured sources in the API/UI.
- FastAPI endpoints: `/ask`, `/admin/upload`, `/admin/documents`, `/admin/reindex`, `/health`.
- Single-page, mobile-friendly chat UI with refusal styling and collapsible sources.
- Password-protected admin UI at `/admin` to upload, replace, download, delete, and reindex PDFs.
- `rag` and ungrounded `baseline` evaluation modes.
- CSV logging limited to the approved fields.
- pytest tests that do not need API keys, network access, or model downloads.

## Project layout

```
rag-advisor/
  documents/              # put official PDFs here
  data/                   # gold.csv, logs.csv, Chroma persistence
  src/
    config.py             # all settings from env with defaults
    auth.py               # password hashing and signed admin session tokens
    ingest.py             # PDF -> page-aware chunks -> embeddings -> Chroma
    retriever.py          # query embedding, search, similarity conversion
    llm.py                # Gemini and OpenAI-compatible adapters
    rag.py                # threshold, prompt, answer, citations, logging
    api.py                # FastAPI app
    logger.py             # five-field CSV logger
  web/index.html          # chat UI
  web/admin.html          # document admin UI
  eval/
    run_eval.py           # runs data/gold.csv through both modes
    ragas_eval.py         # optional RAGAS metrics
    summarize.py          # Markdown tables + manual grading sheet
  tests/
  README.md
  ARCHITECTURE.md
  requirements.txt
  requirements-dev.txt
  .env.example
  Dockerfile
  docker-compose.yml
```

## Requirements

- Python **3.11+**
- Network access on first run to download the embedding model
- An LLM API key (Gemini, OpenAI, or another OpenAI-compatible endpoint)
- Official text-based PDFs. Image-only/scanned PDFs need OCR, which this prototype does not include.

## Setup

```bash
cd rag-advisor

python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env
# Edit .env: set LLM_MODEL and LLM_API_KEY.

# Generate admin credentials (paste the printed hashes into .env):
python -m src.auth hash-password       # prompt for a password, prints ADMIN_PASSWORD_HASH
python -m src.auth generate-secret     # prints ADMIN_SESSION_SECRET
```

Put real university PDFs in `documents/`. Do not add invented policy documents.

## Configuration

All settings are environment variables, loaded from `.env` by `python-dotenv`.

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini`, `openai`, `openai-compatible`, `ollama`, `openrouter`, `groq`, `together`, or `local` |
| `LLM_MODEL` | *(required)* | Provider model name, e.g. `gemini-3.5-flash` or `gpt-4o-mini` |
| `LLM_API_KEY` | *(empty)* | API key. Required for Gemini/OpenAI-style hosted providers |
| `LLM_BASE_URL` | *(empty)* | Base URL for OpenAI-compatible servers; defaults to OpenAI for `openai` |
| `LLM_TIMEOUT_SECONDS` | `60` | Per-request HTTP timeout |
| `LLM_MAX_OUTPUT_TOKENS` | `4096` | Response cap |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Any sentence-transformers model |
| `EMBED_BATCH_SIZE` | `64` | Chunks embedded per batch |
| `CHUNK_WORDS` | `300` | Words per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap in words; must be smaller than `CHUNK_WORDS` |
| `TOP_K` | `4` | Chunks retrieved per question |
| `THRESHOLD` | `0.35` | Minimum cosine similarity; below this the bot refuses |
| `ADMIN_USERNAME` | `admin` | Admin login username |
| `ADMIN_PASSWORD_HASH` | *(empty)* | PBKDF2 hash from `python -m src.auth hash-password`; empty disables admin login |
| `ADMIN_SESSION_SECRET` | *(empty)* | HMAC secret from `python -m src.auth generate-secret`; at least 32 characters |
| `ADMIN_SESSION_MAX_AGE_SECONDS` | `28800` | Signed session lifetime (8 hours) |
| `ADMIN_COOKIE_SECURE` | `false` | Set `true` when serving admin over HTTPS |
| `DOCUMENTS_DIR` | `documents` | PDF directory |
| `DATA_DIR` | `data` | Runtime data directory |
| `CHROMA_DIR` | `data/chroma` | Chroma persistence directory |
| `LOG_PATH` | `data/logs.csv` | Interaction log |
| `GOLD_PATH` | `data/gold.csv` | Evaluation questions |
| `MAX_QUESTION_CHARS` | `4000` | API question limit |
| `MAX_UPLOAD_BYTES` | `52428800` | 50 MB upload limit |

Similarity is `1 - cosine_distance`, as required. The threshold is inclusive: a score exactly equal to `THRESHOLD` is allowed.

> If you change `EMBEDDING_MODEL`, re-ingest with `--reset`. Vector dimensions and meanings change, so old vectors must not be reused.

## Ingest documents

```bash
python -m src.ingest            # sync PDFs; re-runs do not duplicate chunks
python -m src.ingest --reset    # delete collection and rebuild from all PDFs
```

The first run downloads the embedding model. Ingestion prints JSON with PDF/page/chunk counts, empty pages, and errors. Pages with no extractable text are listed under `empty_pages` because OCR is not implemented.

Use `--reset` after deleting a PDF, replacing it with a different document, or changing the embedding model. Without reset, each present PDF is synchronised by deterministic chunk IDs, including removal of that PDF's stale chunks.

## Run the app

```bash
uvicorn src.api:app --reload --host 127.0.0.1 --port 8000 --no-access-log
```

Open <http://127.0.0.1:8000> for the chat UI. Interactive API docs are at <http://127.0.0.1:8000/docs>. The document admin UI is at <http://127.0.0.1:8000/admin>.

## API

### `POST /ask`

```bash
curl -s http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"What are the graduation requirements?"}' | python -m json.tool
```

Optional `"mode": "baseline"` is for evaluation only and returns an ungrounded answer with no sources.

Grounded response schema:

```json
{
  "answer": "Answer text with a deterministic source footer...\n\nSources:\n- handbook.pdf, page 12",
  "sources": [
    {"source": "handbook.pdf", "page": 12, "score": 0.8231}
  ],
  "seconds": 1.2345,
  "refused": false
}
```

Refusal response: `refused` is `true`, `sources` is `[]`, and `answer` is the fixed refusal message. The LLM is not called.

### Admin login and endpoints

Admin endpoints require a signed-in session. The password is never sent to or stored by the browser; only a signed session token is kept in an `HttpOnly`, `SameSite=Strict` cookie scoped to `/admin`. The cookie is valid for `ADMIN_SESSION_MAX_AGE_SECONDS`; rotating `ADMIN_SESSION_SECRET` invalidates every existing session.

If `ADMIN_PASSWORD_HASH` or `ADMIN_SESSION_SECRET` is empty, admin login is disabled and admin endpoints return `503`. An unauthenticated request returns `401`.

The admin UI at <http://127.0.0.1:8000/admin> manages the same operations in a browser. Sign in with `ADMIN_USERNAME` and the password whose hash is stored in `ADMIN_PASSWORD_HASH`, then upload or replace a PDF, list indexed documents, download, delete, and rebuild the index.

```bash
export ADMIN_USERNAME="admin"
read -rs ADMIN_PASSWORD   # prompts; avoids putting the password in shell history

curl -s -c /tmp/miva-admin.cookies \
  -X POST http://127.0.0.1:8000/admin/login \
  -H 'Content-Type: application/json' \
  -d "{\"username\":\"$ADMIN_USERNAME\",\"password\":\"$ADMIN_PASSWORD\"}"

curl -b /tmp/miva-admin.cookies http://127.0.0.1:8000/admin/session

curl -b /tmp/miva-admin.cookies -X POST http://127.0.0.1:8000/admin/reindex

curl -b /tmp/miva-admin.cookies -X POST http://127.0.0.1:8000/admin/upload \
  -F "file=@documents/new-policy.pdf"

curl -b /tmp/miva-admin.cookies http://127.0.0.1:8000/admin/documents

curl -b /tmp/miva-admin.cookies -X DELETE \
  http://127.0.0.1:8000/admin/documents/old-policy.pdf

curl -b /tmp/miva-admin.cookies -X POST http://127.0.0.1:8000/admin/logout
```

Upload validates the PDF signature and readability, saves it into `documents/`, and rebuilds the collection. Uploading a file whose name already exists replaces that document. `GET /admin/documents` lists each PDF with its page count, indexed chunk count, size, and modified time. `GET /admin/documents/{filename}/download` returns the stored PDF. `DELETE /admin/documents/{filename}` removes the PDF and rebuilds the index so its passages can no longer be retrieved.

Set `ADMIN_COOKIE_SECURE=true` when the app is served over HTTPS so the browser only sends the session cookie over TLS.

### `GET /health`

Returns status, collection chunk count, embedding model, provider, and threshold. It does not call the LLM.

## Logging

Every `/ask` and baseline call through `src.rag.answer(..., log=True)` appends to `data/logs.csv` with exactly these fields:

```
timestamp,question,response_time_seconds,refused,sources
```

No IP address, session, user ID, or other metadata is stored. The UI warns students not to share personal or sensitive information, because the question text itself is logged as required. The documented Uvicorn commands use `--no-access-log` because access logs can contain client IP addresses; if you add a reverse proxy, configure or disable its access logs too.

## Evaluation

Add real questions and reference answers to `data/gold.csv`:

```csv
id,category,question,reference_answer,source_page
```

Required columns: `id`, `category`, `question`, `reference_answer`, `source_page`.

Run both modes:

```bash
python -m eval.run_eval
```

This writes `eval/results.csv` with exactly `id,mode,answer,sources,seconds,refused`. By default it runs the same questions through `rag` and ungrounded `baseline`.

Then produce report tables:

```bash
python -m eval.summarize
```

`summarize.py`:

- creates `eval/grading.csv` with the answer, sources, gold reference, and **blank** `correct`, `partly`, `incorrect` columns;
- prints and saves `eval/summary.md` with refusal rates, response-time mean/median/p95, RAG-vs-baseline coverage, and accuracy by category;
- never auto-grades accuracy.

Fill one of the three grading columns per row (for example `1` or `x`), then run `python -m eval.summarize` again. Strict accuracy is reported as `correct / graded`; partial answers are counted separately, not weighted.

### Optional RAGAS metrics

```bash
pip install "ragas>=0.2" datasets pandas
# RAGAS needs its own evaluator LLM credentials, typically OPENAI_API_KEY
python -m eval.ragas_eval
```

This re-retrieves contexts for each non-refused RAG answer and computes faithfulness, answer relevancy, context precision, and context recall. It is optional and not part of the test suite.

## Tests

```bash
pytest -q
```

Tests mock the LLM, embeddings, and vector store where needed, so no API key or model download is required. Coverage includes:

- chunk overlap, page metadata, stable chunk IDs;
- idempotent re-ingestion and stale-chunk removal (fake collection);
- retrieval similarity conversion and ordering;
- below-threshold refusal without an LLM call;
- citations on every grounded answer;
- exact log schema (five fields only);
- LLM adapter request shape, temperature `0`, and key handling;
- PBKDF2 password hashing, session-token signing/expiry/tamper rejection;
- admin login/logout/session cookies, upload/list/download/delete checks, and UI serving;
- `/ask` JSON schema and validation.

## Docker

```bash
cp .env.example .env
# Edit .env first: LLM_MODEL, LLM_API_KEY, ADMIN_PASSWORD_HASH, ADMIN_SESSION_SECRET
docker compose up --build
```

Then ingest the PDFs inside the container:

```bash
docker compose exec rag-advisor python -m src.ingest --reset
```

Open <http://localhost:8000>. `./documents` and `./data` are bind-mounted, so PDFs, Chroma data, logs, and model cache persist. The first build downloads PyTorch and is large.

## Accuracy assumptions and limitations

- **Per-page chunks.** A chunk never crosses a page boundary, so every cited page is exact. A sentence split across pages may be separated into two chunks.
- **No OCR.** Image-only pages produce no text and are reported as empty. Use text-based PDFs or add OCR before ingestion.
- **English embedding model.** `all-MiniLM-L6-v2` is English-focused. Choose a multilingual embedding model and reset the index if needed.
- **Threshold needs calibration.** `0.35` is a starting point, not a validated policy. Tune it against your gold set: lower means more answers (and more hallucination risk), higher means more refusals.
- **Grounded means retrieved.** The prompt forbids outside knowledge, and the source footer is generated from retrieved metadata. This guarantees source/page display but does not formally prove every model sentence is entailed by the context; use the manual/RAGAS evaluation for that.
- **Baseline is ungrounded.** `mode="baseline"` intentionally sends no context, so it can hallucinate. Use it only for comparison, not for student answers.
- **No end-user authentication or rate limiting.** Add these plus HTTPS behind a reverse proxy before production.
- **Admin auth is single-user.** It uses a PBKDF2 password hash and a signed `HttpOnly` session cookie, but has no account recovery, roles, MFA, or login rate limiting. Set `ADMIN_COOKIE_SECURE=true` behind HTTPS and rotate `ADMIN_SESSION_SECRET` to invalidate sessions.
- **Question text is logged** because the specification requires it. Do not enter personal data.

## Troubleshooting

- **`LLM_MODEL is required` / `LLM_API_KEY is required`**: fill in `.env` and restart the server.
- **Model download is slow**: the first ingestion or first query downloads the sentence-transformers model. In Docker, `HF_HOME` is persisted under `data/huggingface`.
- **No results / always refuses**: run ingestion and check `GET /health` for a non-zero chunk count.
- **Stale or incorrect retrieval after replacing a PDF**: run `python -m src.ingest --reset`.
- **Dimension mismatch after changing embeddings**: reset the collection and re-ingest.
- **Admin endpoint returns 503**: `ADMIN_PASSWORD_HASH` or `ADMIN_SESSION_SECRET` is empty; generate both, set them in `.env`, and restart.
- **Admin login fails**: regenerate the hash with `python -m src.auth hash-password` and make sure `ADMIN_USERNAME` matches. A changed password requires a new hash and a restart.
- **Admin session expires immediately**: `ADMIN_SESSION_SECRET` must be at least 32 characters; changing it signs out all sessions.
- **Intel macOS dependency conflict**: the requirements pin `numpy<2` and `transformers<5` because the newest PyTorch wheel for Intel Macs is 2.2.2. Keep those pins unless you have verified newer compatible versions.
