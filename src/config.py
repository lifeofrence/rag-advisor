"""Central configuration.

All values can be overridden through environment variables or a local ``.env``
file.  Secrets are never hard-coded here.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or value == "" else value


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError("{} must be an integer, got {!r}".format(name, raw)) from exc


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError("{} must be a number, got {!r}".format(name, raw)) from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError("{} must be a boolean, got {!r}".format(name, raw))


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    path = Path(raw).expanduser() if raw else default
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


DOCUMENTS_DIR = _env_path("DOCUMENTS_DIR", PROJECT_ROOT / "documents")
DATA_DIR = _env_path("DATA_DIR", PROJECT_ROOT / "data")
CHROMA_DIR = _env_path("CHROMA_DIR", DATA_DIR / "chroma")
LOG_PATH = _env_path("LOG_PATH", DATA_DIR / "logs.csv")
GOLD_PATH = _env_path("GOLD_PATH", DATA_DIR / "gold.csv")
EVAL_RESULTS_PATH = _env_path("EVAL_RESULTS_PATH", PROJECT_ROOT / "eval" / "results.csv")
EVAL_GRADING_PATH = _env_path("EVAL_GRADING_PATH", PROJECT_ROOT / "eval" / "grading.csv")
EVAL_SUMMARY_PATH = _env_path("EVAL_SUMMARY_PATH", PROJECT_ROOT / "eval" / "summary.md")
WEB_DIR = PROJECT_ROOT / "web"

COLLECTION_NAME = _env_str("CHROMA_COLLECTION", "miva_advisor")
EMBEDDING_MODEL = _env_str("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
CHUNK_WORDS = _env_int("CHUNK_WORDS", 300)
OVERLAP = _env_int("CHUNK_OVERLAP", 50)
TOP_K = _env_int("TOP_K", 4)
THRESHOLD = _env_float("THRESHOLD", 0.35)
EMBED_BATCH_SIZE = _env_int("EMBED_BATCH_SIZE", 64)

LLM_PROVIDER = _env_str("LLM_PROVIDER", "gemini")
LLM_MODEL = _env_str("LLM_MODEL", "")
LLM_API_KEY = _env_str("LLM_API_KEY", "")
LLM_BASE_URL = _env_str("LLM_BASE_URL", "")
LLM_TIMEOUT_SECONDS = _env_float("LLM_TIMEOUT_SECONDS", 60.0)
LLM_TEMPERATURE = 0.0
LLM_MAX_OUTPUT_TOKENS = _env_int("LLM_MAX_OUTPUT_TOKENS", 4096)

ADMIN_USERNAME = _env_str("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD_HASH = _env_str("ADMIN_PASSWORD_HASH", "")
ADMIN_SESSION_SECRET = _env_str("ADMIN_SESSION_SECRET", "")
ADMIN_SESSION_MAX_AGE_SECONDS = _env_int("ADMIN_SESSION_MAX_AGE_SECONDS", 8 * 60 * 60)
ADMIN_COOKIE_SECURE = _env_bool("ADMIN_COOKIE_SECURE", False)
MAX_QUESTION_CHARS = _env_int("MAX_QUESTION_CHARS", 4000)
MAX_UPLOAD_BYTES = _env_int("MAX_UPLOAD_BYTES", 50 * 1024 * 1024)

REFUSAL_MESSAGE = _env_str(
    "REFUSAL_MESSAGE",
    (
        "I could not find this information in the official Miva Open University "
        "documents I have access to. Please contact a human academic adviser for help."
    ),
)

if CHUNK_WORDS <= 0:
    raise ValueError("CHUNK_WORDS must be greater than 0")
if OVERLAP < 0 or OVERLAP >= CHUNK_WORDS:
    raise ValueError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_WORDS")
if TOP_K <= 0:
    raise ValueError("TOP_K must be greater than 0")
if not 0 <= THRESHOLD <= 1:
    raise ValueError("THRESHOLD must be between 0 and 1")
if EMBED_BATCH_SIZE <= 0:
    raise ValueError("EMBED_BATCH_SIZE must be greater than 0")
if LLM_TIMEOUT_SECONDS <= 0:
    raise ValueError("LLM_TIMEOUT_SECONDS must be greater than 0")
if LLM_MAX_OUTPUT_TOKENS <= 0:
    raise ValueError("LLM_MAX_OUTPUT_TOKENS must be greater than 0")
if MAX_QUESTION_CHARS <= 0:
    raise ValueError("MAX_QUESTION_CHARS must be greater than 0")
if MAX_UPLOAD_BYTES <= 0:
    raise ValueError("MAX_UPLOAD_BYTES must be greater than 0")
if not ADMIN_USERNAME.strip():
    raise ValueError("ADMIN_USERNAME must not be empty")
if ADMIN_SESSION_MAX_AGE_SECONDS <= 0:
    raise ValueError("ADMIN_SESSION_MAX_AGE_SECONDS must be greater than 0")
if bool(ADMIN_PASSWORD_HASH) != bool(ADMIN_SESSION_SECRET):
    raise ValueError(
        "ADMIN_PASSWORD_HASH and ADMIN_SESSION_SECRET must both be set or both be empty"
    )
if ADMIN_SESSION_SECRET and len(ADMIN_SESSION_SECRET) < 32:
    raise ValueError("ADMIN_SESSION_SECRET must be at least 32 characters")


def ensure_directories() -> None:
    """Create runtime directories without touching user documents."""
    for path in (DOCUMENTS_DIR, DATA_DIR, CHROMA_DIR, LOG_PATH.parent):
        path.mkdir(parents=True, exist_ok=True)
