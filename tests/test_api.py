from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import src.api as api
from src import auth, config

ADMIN_PASSWORD = "test-admin-password"


@pytest.fixture()
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def configure_admin(monkeypatch):
    monkeypatch.setattr(api.config, "ADMIN_USERNAME", "admin")
    monkeypatch.setattr(
        api.config,
        "ADMIN_PASSWORD_HASH",
        auth.hash_password(ADMIN_PASSWORD, iterations=1000),
    )
    monkeypatch.setattr(
        api.config,
        "ADMIN_SESSION_SECRET",
        "test-session-secret-that-is-long-enough-1234567890",
    )
    monkeypatch.setattr(api.config, "ADMIN_SESSION_MAX_AGE_SECONDS", 3600)
    monkeypatch.setattr(api.config, "ADMIN_COOKIE_SECURE", False)


def login(client, password=ADMIN_PASSWORD):
    response = client.post(
        "/admin/login", json={"username": "admin", "password": password}
    )
    assert response.status_code == 200
    return response


def test_ask_returns_expected_schema(client, monkeypatch):
    def fake_answer(question, mode="rag"):
        assert question == "What does the test document say?"
        assert mode == "rag"
        return {
            "answer": "TEST ANSWER.\n\nSources:\n- test.pdf, page 12",
            "sources": [{"source": "test.pdf", "page": 12, "score": 0.87}],
            "seconds": 0.4321,
            "refused": False,
        }

    monkeypatch.setattr(api.app.state, "answer_fn", fake_answer)

    response = client.post("/ask", json={"question": "What does the test document say?"})

    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"answer", "sources", "seconds", "refused"}
    assert isinstance(data["answer"], str)
    assert isinstance(data["seconds"], float)
    assert data["refused"] is False
    assert data["sources"] == [{"source": "test.pdf", "page": 12, "score": 0.87}]


def test_ask_refusal_schema(client, monkeypatch):
    def fake_answer(question, mode="rag"):
        return {
            "answer": config.REFUSAL_MESSAGE,
            "sources": [],
            "seconds": 0.01,
            "refused": True,
        }

    monkeypatch.setattr(api.app.state, "answer_fn", fake_answer)

    response = client.post("/ask", json={"question": "Unanswerable test question"})

    assert response.status_code == 200
    data = response.json()
    assert set(data) == {"answer", "sources", "seconds", "refused"}
    assert data["refused"] is True
    assert data["sources"] == []
    assert data["answer"] == config.REFUSAL_MESSAGE


def test_ask_rejects_empty_question(client):
    response = client.post("/ask", json={"question": ""})
    assert response.status_code == 422


def test_ask_rejects_unknown_mode(client, monkeypatch):
    monkeypatch.setattr(
        api.app.state,
        "answer_fn",
        lambda question, mode="rag": {
            "answer": "",
            "sources": [],
            "seconds": 0.0,
            "refused": False,
        },
    )
    response = client.post("/ask", json={"question": "Question", "mode": "made-up"})
    assert response.status_code == 422


def test_root_serves_chat_ui(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Miva Academic Adviser" in response.text


def test_admin_page_served(client):
    response = client.get("/admin")
    assert response.status_code == 200
    assert "Document Admin" in response.text


def test_admin_login_sets_httponly_session_cookie(client, monkeypatch):
    configure_admin(monkeypatch)

    response = login(client)

    assert response.json()["username"] == "admin"
    cookie = response.headers.get("set-cookie", "").lower()
    assert "miva_admin_session=" in cookie
    assert "httponly" in cookie
    assert "samesite=strict" in cookie
    assert "path=/admin" in cookie


def test_admin_login_rejects_wrong_password_and_username(client, monkeypatch):
    configure_admin(monkeypatch)

    wrong_password = client.post(
        "/admin/login", json={"username": "admin", "password": "wrong"}
    )
    wrong_username = client.post(
        "/admin/login", json={"username": "someone", "password": ADMIN_PASSWORD}
    )

    assert wrong_password.status_code == 401
    assert wrong_username.status_code == 401
    assert client.get("/admin/session").json()["authenticated"] is False


def test_admin_session_reports_authentication(client, monkeypatch):
    configure_admin(monkeypatch)

    before = client.get("/admin/session").json()
    login(client)
    after = client.get("/admin/session").json()

    assert before == {
        "configured": True,
        "authenticated": False,
        "username": None,
        "expires_at": None,
    }
    assert after["configured"] is True
    assert after["authenticated"] is True
    assert after["username"] == "admin"
    assert isinstance(after["expires_at"], int)


def test_admin_logout_clears_session(client, monkeypatch):
    configure_admin(monkeypatch)
    login(client)

    response = client.post("/admin/logout")

    assert response.status_code == 200
    assert client.get("/admin/session").json()["authenticated"] is False
    assert client.get("/admin/documents").status_code == 401


def test_admin_endpoints_disabled_without_credentials(client, monkeypatch):
    monkeypatch.setattr(api.config, "ADMIN_PASSWORD_HASH", "")
    monkeypatch.setattr(api.config, "ADMIN_SESSION_SECRET", "")

    assert client.post("/admin/reindex").status_code == 503
    assert (
        client.post(
            "/admin/login", json={"username": "admin", "password": "anything"}
        ).status_code
        == 503
    )
    session = client.get("/admin/session").json()
    assert session["configured"] is False
    assert session["authenticated"] is False


def test_admin_reindex_requires_login(client, monkeypatch):
    configure_admin(monkeypatch)

    assert client.post("/admin/reindex").status_code == 401


def test_admin_reindex_after_login(client, monkeypatch):
    configure_admin(monkeypatch)
    monkeypatch.setattr(
        api,
        "ingest_all",
        lambda reset=False: {"pdfs": 0, "pages": 0, "chunks": 0, "collection_count": 0},
    )
    login(client)

    response = client.post("/admin/reindex")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_rejects_non_pdf(client, monkeypatch):
    configure_admin(monkeypatch)
    login(client)

    response = client.post(
        "/admin/upload",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )

    assert response.status_code == 400


def test_upload_rejects_unreadable_pdf(client, monkeypatch):
    configure_admin(monkeypatch)
    login(client)

    response = client.post(
        "/admin/upload",
        files={"file": ("bad.pdf", b"%PDF-not really a pdf", "application/pdf")},
    )

    assert response.status_code == 400


class FakeCollection:
    def __init__(self, counts=None):
        self.counts = counts or {}

    def get(self, where=None, include=None):
        source = (where or {}).get("source")
        count = self.counts.get(source, 0)
        return {"ids": [str(index) for index in range(count)]}


def test_admin_documents_lists_pdfs(client, monkeypatch, tmp_path):
    configure_admin(monkeypatch)
    login(client)
    monkeypatch.setattr(api.config, "DOCUMENTS_DIR", tmp_path)
    (tmp_path / "handbook.pdf").write_bytes(b"%PDF-1.4\nnot a real pdf\n")
    (tmp_path / "notes.txt").write_text("ignored")
    monkeypatch.setattr(
        api,
        "get_collection",
        lambda: FakeCollection({"handbook.pdf": 3}),
    )

    response = client.get("/admin/documents")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert data["total_chunks"] == 3
    document = data["documents"][0]
    assert document["name"] == "handbook.pdf"
    assert document["chunks"] == 3
    assert document["indexed"] is True
    assert document["size_bytes"] > 0


def test_admin_documents_requires_login(client, monkeypatch, tmp_path):
    configure_admin(monkeypatch)
    monkeypatch.setattr(api.config, "DOCUMENTS_DIR", tmp_path)

    assert client.get("/admin/documents").status_code == 401


def test_admin_delete_removes_pdf_and_reindexes(client, monkeypatch, tmp_path):
    configure_admin(monkeypatch)
    login(client)
    monkeypatch.setattr(api.config, "DOCUMENTS_DIR", tmp_path)
    document = tmp_path / "old.pdf"
    document.write_bytes(b"%PDF-1.4\n")
    reindexed = {}

    def fake_ingest(reset=False):
        reindexed["reset"] = reset
        return {"pdfs": 0, "pages": 0, "chunks": 0, "collection_count": 0}

    monkeypatch.setattr(api, "ingest_all", fake_ingest)

    response = client.delete("/admin/documents/old.pdf")

    assert response.status_code == 200
    assert response.json()["deleted"] == "old.pdf"
    assert reindexed["reset"] is True
    assert not document.exists()


def test_admin_delete_missing_document_returns_404(client, monkeypatch, tmp_path):
    configure_admin(monkeypatch)
    login(client)
    monkeypatch.setattr(api.config, "DOCUMENTS_DIR", tmp_path)

    response = client.delete("/admin/documents/missing.pdf")

    assert response.status_code == 404


def test_admin_delete_rejects_non_pdf_filename(client, monkeypatch, tmp_path):
    configure_admin(monkeypatch)
    login(client)
    monkeypatch.setattr(api.config, "DOCUMENTS_DIR", tmp_path)

    response = client.delete("/admin/documents/notes.txt")

    assert response.status_code == 400


def test_admin_download_returns_pdf(client, monkeypatch, tmp_path):
    configure_admin(monkeypatch)
    login(client)
    monkeypatch.setattr(api.config, "DOCUMENTS_DIR", tmp_path)
    content = b"%PDF-1.4\ntest document\n"
    (tmp_path / "handbook.pdf").write_bytes(content)

    response = client.get("/admin/documents/handbook.pdf/download")

    assert response.status_code == 200
    assert response.content == content
    assert response.headers["content-type"].startswith("application/pdf")
