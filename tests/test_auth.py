from __future__ import annotations

from src import auth


def test_password_hash_roundtrip():
    encoded = auth.hash_password("correct horse battery staple", iterations=1000)

    assert encoded.startswith("pbkdf2_sha256$1000$")
    assert auth.verify_password("correct horse battery staple", encoded) is True
    assert auth.verify_password("wrong password", encoded) is False


def test_password_hash_uses_random_salt():
    first = auth.hash_password("same password", iterations=1000)
    second = auth.hash_password("same password", iterations=1000)

    assert first != second
    assert auth.verify_password("same password", first) is True
    assert auth.verify_password("same password", second) is True


def test_verify_password_rejects_malformed_hashes():
    assert auth.verify_password("password", "") is False
    assert auth.verify_password("password", "not-a-hash") is False
    assert auth.verify_password("password", "md5$1$c2FsdA$aGFzaA") is False
    assert auth.verify_password("password", "pbkdf2_sha256$0$c2FsdA$aGFzaA") is False


def test_session_token_roundtrip():
    secret = "a" * 48
    token = auth.create_session_token("admin", secret, 3600, now=1000)

    payload = auth.verify_session_token(token, secret, now=1001)

    assert payload is not None
    assert payload["sub"] == "admin"
    assert payload["iat"] == 1000
    assert payload["exp"] == 4600


def test_session_token_expires():
    secret = "a" * 48
    token = auth.create_session_token("admin", secret, 60, now=1000)

    assert auth.verify_session_token(token, secret, now=1059) is not None
    assert auth.verify_session_token(token, secret, now=1060) is None


def test_session_token_rejects_tampering_and_wrong_secret():
    secret = "a" * 48
    token = auth.create_session_token("admin", secret, 3600, now=1000)
    body, signature = token.split(".")
    tampered_body = ("B" if body[0] != "B" else "C") + body[1:]
    tampered_signature = ("A" if signature[0] != "A" else "B") + signature[1:]

    assert auth.verify_session_token(body + "." + tampered_signature, secret) is None
    assert auth.verify_session_token(tampered_body + "." + signature, secret) is None
    assert auth.verify_session_token(token, "b" * 48) is None
    assert auth.verify_session_token(None, secret) is None


def test_session_token_rejects_far_future_issue_time():
    secret = "a" * 48
    token = auth.create_session_token("admin", secret, 3600, now=2000)

    assert auth.verify_session_token(token, secret, now=1000) is None
