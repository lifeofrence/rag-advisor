"""Password hashing and signed admin session tokens.

Only the Python standard library is used.  Passwords are stored as
PBKDF2-HMAC-SHA256 hashes and session tokens are HMAC-SHA256 signed.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from typing import Any, Dict, Optional

PASSWORD_SCHEME = "pbkdf2_sha256"
PASSWORD_ITERATIONS = 600_000
SESSION_COOKIE_NAME = "miva_admin_session"


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(value + padding)


def hash_password(
    password: str,
    iterations: int = PASSWORD_ITERATIONS,
    salt: Optional[bytes] = None,
) -> str:
    if not password:
        raise ValueError("password must not be empty")
    if iterations < 1:
        raise ValueError("iterations must be greater than zero")
    salt = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, int(iterations)
    )
    return "{}${}${}${}".format(
        PASSWORD_SCHEME,
        int(iterations),
        _b64encode(salt),
        _b64encode(digest),
    )


def verify_password(password: str, encoded_hash: str) -> bool:
    if not password or not encoded_hash:
        return False
    try:
        scheme, iterations_raw, salt_raw, digest_raw = encoded_hash.split("$", 3)
        if scheme != PASSWORD_SCHEME:
            return False
        iterations = int(iterations_raw)
        if iterations < 1 or iterations > 10_000_000:
            return False
        salt = _b64decode(salt_raw)
        expected = _b64decode(digest_raw)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, iterations
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def create_session_token(
    username: str,
    secret: str,
    max_age_seconds: int,
    now: Optional[float] = None,
) -> str:
    if not username:
        raise ValueError("username must not be empty")
    if not secret:
        raise ValueError("session secret must not be empty")
    if max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be greater than zero")
    issued_at = int(time.time() if now is None else now)
    payload = {
        "sub": username,
        "iat": issued_at,
        "exp": issued_at + int(max_age_seconds),
    }
    body = _b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signature = hmac.new(
        secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
    ).digest()
    return "{}.{}".format(body, _b64encode(signature))


def verify_session_token(
    token: Optional[str],
    secret: str,
    now: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    if not token or not secret or token.count(".") != 1:
        return None
    try:
        body, signature_raw = token.split(".", 1)
        expected = hmac.new(
            secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(_b64decode(signature_raw), expected):
            return None
        payload = json.loads(_b64decode(body).decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    subject = payload.get("sub")
    expires_at = payload.get("exp")
    issued_at = payload.get("iat")
    if not isinstance(subject, str) or not subject:
        return None
    if not isinstance(expires_at, int) or not isinstance(issued_at, int):
        return None
    current = int(time.time() if now is None else now)
    if expires_at <= current or issued_at > current + 300:
        return None
    return payload


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description="Admin authentication helpers.")
    parser.add_argument(
        "command",
        choices=["hash-password", "generate-secret"],
        help="hash-password prompts for a password; generate-secret prints a session secret",
    )
    args = parser.parse_args(argv)

    if args.command == "generate-secret":
        print(secrets.token_urlsafe(48))
        return 0

    password = getpass.getpass("Admin password: ")
    confirmation = getpass.getpass("Confirm admin password: ")
    if password != confirmation:
        print("Passwords do not match.", file=sys.stderr)
        return 1
    if not password:
        print("Password must not be empty.", file=sys.stderr)
        return 1
    print(hash_password(password))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
