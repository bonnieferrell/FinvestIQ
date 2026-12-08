"""Password hashing, JWT tokens and login throttling."""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any, Optional

import bcrypt
from jose import JWTError, jwt

from .config import get_settings
from .core import password_policy_violations

MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 15


class TokenError(Exception):
    """Raised for invalid, expired or wrong-type tokens."""


def hash_password(password: str) -> str:
    """bcrypt hash (passwords are truncated to bcrypt's 72-byte limit explicitly)."""
    return bcrypt.hashpw(password.encode("utf-8")[:72], bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8")[:72], hashed.encode("utf-8"))
    except ValueError:
        return False


def validate_password(password: str, *, email: str = "", full_name: str = "") -> list[str]:
    """Policy violations for a new password (empty list when acceptable)."""
    return password_policy_violations(password, user_inputs=[email, full_name])


def _create_token(subject: str, token_type: str, expires: dt.timedelta, extra: Optional[dict[str, Any]] = None) -> str:
    settings = get_settings()
    now = dt.datetime.now(dt.timezone.utc)
    claims: dict[str, Any] = {"sub": subject, "type": token_type, "iat": int(now.timestamp()),
                              "exp": int((now + expires).timestamp()), "jti": str(uuid.uuid4())}
    if extra:
        claims.update(extra)
    return jwt.encode(claims, settings.secret_key, algorithm=settings.jwt_algorithm)


def create_access_token(user_id: str, role: str, organization_id: Optional[str]) -> str:
    settings = get_settings()
    return _create_token(user_id, "access", dt.timedelta(minutes=settings.access_token_minutes),
                         {"role": role, "org": organization_id})


def create_refresh_token(user_id: str) -> str:
    return _create_token(user_id, "refresh", dt.timedelta(days=get_settings().refresh_token_days))


def decode_token(token: str, expected_type: str = "access") -> dict[str, Any]:
    settings = get_settings()
    try:
        claims = jwt.decode(token, settings.secret_key, algorithms=[settings.jwt_algorithm])
    except JWTError as exc:
        raise TokenError("invalid or expired token") from exc
    if claims.get("type") != expected_type:
        raise TokenError(f"expected a {expected_type} token")
    return claims


def is_locked(locked_until: Optional[dt.datetime]) -> bool:
    if locked_until is None:
        return False
    if locked_until.tzinfo is None:
        locked_until = locked_until.replace(tzinfo=dt.timezone.utc)
    return locked_until > dt.datetime.now(dt.timezone.utc)


def lockout_until() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=LOCKOUT_MINUTES)
