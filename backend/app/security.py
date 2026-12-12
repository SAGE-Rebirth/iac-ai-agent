"""Password hashing, session tokens, secret encryption and redaction."""

import hashlib
import re
import secrets

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from cryptography.fernet import Fernet

from app.config import get_settings

_hasher = PasswordHasher()
# Verified when an account doesn't exist, so response time doesn't reveal which emails do.
_DUMMY_HASH = _hasher.hash(secrets.token_hex(16))


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(password: str, stored: str | None) -> bool:
    try:
        return _hasher.verify(stored or _DUMMY_HASH, password) and stored is not None
    except (VerificationError, InvalidHashError):
        return False


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def encrypt(value: str) -> str:
    key = get_settings().encryption_key.get_secret_value()
    return Fernet(key.encode()).encrypt(value.encode()).decode()


def decrypt(value: str) -> str:
    key = get_settings().encryption_key.get_secret_value()
    return Fernet(key.encode()).decrypt(value.encode()).decode()


REDACTED = "[REDACTED]"
_WHOLE = [
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"),
    re.compile(r"\bAIza[A-Za-z0-9_\-]{30,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]+"),
]
_URL_PASSWORD = re.compile(r"(\b[a-z][a-z0-9+.\-]*://[^\s:/@]*:)([^\s@/]+)(@)", re.I)
# Literal assignments only: references such as ${VAR}, var.x and <placeholder> stay readable, quoted or not.
# A quoted value runs to its own closing quote, so a passphrase with spaces or an apostrophe is hidden whole.
_VALUE = (
    r"""(?P<q>["'])?(?!\$|var\.|<|\{\{|!|data\.|local\.|aws_)(?P<val>(?(q)(?:(?!(?P=q))[^\n]){6,}|[^\s"',;]{6,}))"""
)
_ASSIGNMENT = re.compile(
    r"""(?P<key>[\w\-.]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key|private[_-]?key)[\w\-]*"""
    rf"""["']?\s*[:=]\s*){_VALUE}""",
    re.I,
)
# Keys that hold a secret under a name the rule above can't use without catching words like "author":
# docker config "auth", kubeconfig "client-key-data".
_EXACT_KEY = re.compile(rf"""(?P<key>(?<![\w-])["']?(?:auth|[\w-]*key-data)["']?\s*[:=]\s*){_VALUE}""", re.I)
# .netrc entries, wherever the file was renamed to. The tokens may share a line or each have their own,
# up to the next entry: "machine host" then "login me" then "password value".
_NETRC = re.compile(
    r"(^[ \t]*(?:machine[ \t]+\S+|default)\b(?:(?!^[ \t]*(?:machine|default)\b)[\s\S]){0,500}?\bpassword[ \t]+)(\S+)",
    re.I | re.M,
)


def redact_credentials(text: str) -> str:
    """Known credential formats only. Safe for code, where guessing from names would break it."""
    for pattern in _WHOLE:
        text = pattern.sub(REDACTED, text)
    return text


def redact(text: str) -> str:
    text = redact_credentials(text)
    text = _URL_PASSWORD.sub(rf"\1{REDACTED}\3", text)
    text = _NETRC.sub(rf"\1{REDACTED}", text)
    text = _EXACT_KEY.sub(lambda m: f"{m['key']}{m['q'] or ''}{REDACTED}", text)
    return _ASSIGNMENT.sub(lambda m: f"{m['key']}{m['q'] or ''}{REDACTED}", text)


def contains_credential(text: str) -> bool:
    """High-confidence credential formats only, so ordinary config isn't rejected."""
    return any(pattern.search(text) for pattern in _WHOLE)
