"""FastAPI application for the academic advising RAG chatbot."""

from __future__ import annotations

import hmac
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import auth
from . import config
from . import rag as rag_module
from .ingest import get_collection, ingest_all
from .llm import LLMConfigurationError, LLMError


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=config.MAX_QUESTION_CHARS)
    mode: Literal["rag", "baseline"] = "rag"


class SourceModel(BaseModel):
    source: str
    page: int
    score: float


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceModel]
    seconds: float
    refused: bool


class AdminLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=200)
    password: str = Field(min_length=1, max_length=1024)


app = FastAPI(
    title="Miva Academic Advising RAG",
    description="Answers only from official university documents, with citations.",
    version="1.0.0",
)


def _default_answer(question: str, mode: str = "rag") -> Dict[str, Any]:
    return rag_module.answer(question, mode=mode)


app.state.answer_fn = _default_answer

if config.WEB_DIR.exists():
    app.mount("/web", StaticFiles(directory=str(config.WEB_DIR)), name="web")


@app.exception_handler(LLMConfigurationError)
async def llm_configuration_error_handler(_request: Any, _exc: LLMConfigurationError) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "detail": "The language model is not configured. Set LLM_PROVIDER, LLM_MODEL, and LLM_API_KEY."
        },
    )


@app.exception_handler(LLMError)
async def llm_error_handler(_request: Any, _exc: LLMError) -> JSONResponse:
    return JSONResponse(
        status_code=502,
        content={"detail": "The language model request failed. Please try again."},
    )


def _require_admin(request: Request) -> str:
    if not config.ADMIN_PASSWORD_HASH or not config.ADMIN_SESSION_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Admin login is not configured. Set ADMIN_PASSWORD_HASH and ADMIN_SESSION_SECRET.",
        )
    token = request.cookies.get(auth.SESSION_COOKIE_NAME)
    payload = auth.verify_session_token(token, config.ADMIN_SESSION_SECRET)
    if not payload or payload.get("sub") != config.ADMIN_USERNAME:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return str(payload["sub"])


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=auth.SESSION_COOKIE_NAME,
        value=token,
        max_age=config.ADMIN_SESSION_MAX_AGE_SECONDS,
        httponly=True,
        samesite="strict",
        secure=config.ADMIN_COOKIE_SECURE,
        path="/admin",
    )


def _validated_pdf_name(filename: str) -> str:
    name = Path(filename).name
    if (
        not name
        or name != filename
        or name.startswith(".")
        or not name.lower().endswith(".pdf")
    ):
        raise HTTPException(status_code=400, detail="Invalid PDF filename.")
    return name


def _document_path(filename: str) -> Path:
    return config.DOCUMENTS_DIR / _validated_pdf_name(filename)


def _chunk_count_for_source(source: str) -> int:
    try:
        result = get_collection().get(where={"source": source}, include=[])
        return len(result.get("ids") or [])
    except Exception:
        return 0


def _pdf_page_count(path: Path) -> Optional[int]:
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def _document_info(path: Path) -> Dict[str, Any]:
    stat = path.stat()
    chunks = _chunk_count_for_source(path.name)
    return {
        "name": path.name,
        "size_bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        "pages": _pdf_page_count(path),
        "chunks": chunks,
        "indexed": chunks > 0,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    vector_store = "ok"
    chunks = 0
    try:
        chunks = int(get_collection().count())
    except Exception:
        vector_store = "unavailable"
    return {
        "status": "ok" if vector_store == "ok" else "degraded",
        "vector_store": vector_store,
        "chunks": chunks,
        "embedding_model": config.EMBEDDING_MODEL,
        "llm_provider": config.LLM_PROVIDER,
        "threshold": config.THRESHOLD,
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    result = app.state.answer_fn(payload.question, mode=payload.mode)
    return AskResponse(**result)


@app.post("/admin/login")
def admin_login(payload: AdminLoginRequest, response: Response) -> Dict[str, Any]:
    if not config.ADMIN_PASSWORD_HASH or not config.ADMIN_SESSION_SECRET:
        raise HTTPException(
            status_code=503,
            detail="Admin login is not configured. Set ADMIN_PASSWORD_HASH and ADMIN_SESSION_SECRET.",
        )
    password_ok = auth.verify_password(payload.password, config.ADMIN_PASSWORD_HASH)
    username_ok = hmac.compare_digest(payload.username, config.ADMIN_USERNAME)
    if not (username_ok and password_ok):
        raise HTTPException(status_code=401, detail="Invalid username or password.")
    token = auth.create_session_token(
        config.ADMIN_USERNAME,
        config.ADMIN_SESSION_SECRET,
        config.ADMIN_SESSION_MAX_AGE_SECONDS,
    )
    _set_session_cookie(response, token)
    return {
        "status": "ok",
        "username": config.ADMIN_USERNAME,
        "expires_in": config.ADMIN_SESSION_MAX_AGE_SECONDS,
    }


@app.get("/admin/session")
def admin_session(request: Request) -> Dict[str, Any]:
    configured = bool(config.ADMIN_PASSWORD_HASH and config.ADMIN_SESSION_SECRET)
    if not configured:
        return {
            "configured": False,
            "authenticated": False,
            "username": None,
            "expires_at": None,
        }
    payload = auth.verify_session_token(
        request.cookies.get(auth.SESSION_COOKIE_NAME),
        config.ADMIN_SESSION_SECRET,
    )
    authenticated = bool(payload and payload.get("sub") == config.ADMIN_USERNAME)
    return {
        "configured": True,
        "authenticated": authenticated,
        "username": config.ADMIN_USERNAME if authenticated else None,
        "expires_at": payload.get("exp") if authenticated and payload else None,
    }


@app.post("/admin/logout")
def admin_logout(response: Response) -> Dict[str, Any]:
    response.delete_cookie(auth.SESSION_COOKIE_NAME, path="/admin")
    return {"status": "ok"}


@app.post("/admin/upload")
async def admin_upload(
    request: Request,
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    _require_admin(request)

    filename = _validated_pdf_name(Path(file.filename or "").name)

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded PDF is too large.")
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")
    try:
        from pypdf import PdfReader

        PdfReader(BytesIO(content))
    except Exception:
        raise HTTPException(status_code=400, detail="Uploaded file is not a readable PDF.")

    config.ensure_directories()
    destination = config.DOCUMENTS_DIR / filename
    replaced = destination.exists()
    destination.write_bytes(content)

    result = await run_in_threadpool(ingest_all, reset=True)
    return {"status": "ok", "uploaded": filename, "replaced": replaced, **result}


@app.get("/admin/documents")
def admin_documents(request: Request) -> Dict[str, Any]:
    _require_admin(request)
    config.ensure_directories()
    paths = sorted(
        (
            path
            for path in config.DOCUMENTS_DIR.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.lower(),
    )
    documents = [_document_info(path) for path in paths]
    return {
        "documents": documents,
        "total": len(documents),
        "total_chunks": sum(int(item["chunks"]) for item in documents),
    }


@app.get("/admin/documents/{filename}/download")
def admin_download_document(filename: str, request: Request) -> FileResponse:
    _require_admin(request)
    path = _document_path(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Document not found.")
    return FileResponse(path, media_type="application/pdf", filename=path.name)


@app.delete("/admin/documents/{filename}")
async def admin_delete_document(filename: str, request: Request) -> Dict[str, Any]:
    _require_admin(request)
    path = _document_path(filename)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Document not found.")
    path.unlink()
    result = await run_in_threadpool(ingest_all, reset=True)
    return {"status": "ok", "deleted": path.name, **result}


@app.post("/admin/reindex")
def admin_reindex(request: Request) -> Dict[str, Any]:
    _require_admin(request)
    result = ingest_all(reset=True)
    return {"status": "ok", **result}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    index_path = config.WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Chat UI not found.")
    return FileResponse(index_path)


@app.get("/admin", include_in_schema=False)
def admin_page() -> FileResponse:
    admin_path = config.WEB_DIR / "admin.html"
    if not admin_path.exists():
        raise HTTPException(status_code=404, detail="Admin UI not found.")
    return FileResponse(admin_path)
