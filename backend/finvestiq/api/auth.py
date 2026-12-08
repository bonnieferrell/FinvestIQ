"""Registration, login, token refresh and password management."""

from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import models, schemas
from ..config import get_settings
from ..core import PLAN_LIMITS, get_platform, slugify
from ..database import get_db
from ..deps import client_ip, get_current_user
from ..security import (MAX_FAILED_LOGINS, TokenError, create_access_token, create_refresh_token, decode_token,
                        hash_password, is_locked, lockout_until, validate_password, verify_password)

router = APIRouter(prefix="/auth", tags=["auth"])


def _tokens(user: models.User) -> schemas.TokenResponse:
    return schemas.TokenResponse(access_token=create_access_token(user.id, user.role, user.organization_id),
                                 refresh_token=create_refresh_token(user.id),
                                 expires_in=get_settings().access_token_minutes * 60)


@router.post("/register", response_model=schemas.TokenResponse, status_code=status.HTTP_201_CREATED)
def register(body: schemas.RegisterRequest, request: Request, db: Session = Depends(get_db)) -> schemas.TokenResponse:
    email = body.email.lower()
    problems = validate_password(body.password, email=email, full_name=body.full_name)
    if problems:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, {"password": problems})
    if db.scalar(select(models.User).where(models.User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "email is already registered")
    org = None
    role = "analyst"
    if body.organization_name:
        slug = slugify(body.organization_name)
        if db.scalar(select(models.Organization).where(models.Organization.slug == slug)):
            raise HTTPException(status.HTTP_409_CONFLICT, "organization name is taken")
        org = models.Organization(name=body.organization_name, slug=slug, plan="professional",
                                  seats=PLAN_LIMITS["professional"]["seats"])
        db.add(org)
        db.flush()
        role = "org_admin"
    user = models.User(email=email, full_name=body.full_name, hashed_password=hash_password(body.password), role=role,
                       organization_id=org.id if org else None)
    db.add(user)
    db.commit()
    get_platform().audit.record("auth.register", "user", actor_id=user.id, organization_id=user.organization_id,
                                resource_id=user.id, ip_address=client_ip(request))
    return _tokens(user)


@router.post("/login", response_model=schemas.TokenResponse)
def login(body: schemas.LoginRequest, request: Request, db: Session = Depends(get_db)) -> schemas.TokenResponse:
    audit = get_platform().audit
    user = db.scalar(select(models.User).where(models.User.email == body.email.lower()))
    generic = HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid email or password")
    if user is None:
        verify_password(body.password, hash_password("timing-equaliser-Aa1!"))
        audit.record("auth.login", "user", outcome="failure", ip_address=client_ip(request), details={"reason": "unknown"})
        raise generic
    if is_locked(user.locked_until):
        raise HTTPException(status.HTTP_423_LOCKED, "account temporarily locked after repeated failures")
    if not verify_password(body.password, user.hashed_password) or not user.is_active:
        user.failed_logins += 1
        if user.failed_logins >= MAX_FAILED_LOGINS:
            user.locked_until = lockout_until()
            user.failed_logins = 0
        db.commit()
        audit.record("auth.login", "user", actor_id=user.id, outcome="failure", ip_address=client_ip(request))
        raise generic
    user.failed_logins = 0
    user.locked_until = None
    user.last_login_at = dt.datetime.now(dt.timezone.utc)
    db.commit()
    audit.record("auth.login", "user", actor_id=user.id, organization_id=user.organization_id, ip_address=client_ip(request))
    return _tokens(user)


@router.post("/refresh", response_model=schemas.TokenResponse)
def refresh(body: schemas.RefreshRequest, db: Session = Depends(get_db)) -> schemas.TokenResponse:
    try:
        claims = decode_token(body.refresh_token, "refresh")
    except TokenError as exc:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, str(exc)) from exc
    user = db.get(models.User, claims["sub"])
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "user not found or inactive")
    return _tokens(user)


@router.get("/me", response_model=schemas.UserOut)
def me(user: models.User = Depends(get_current_user)) -> models.User:
    return user


@router.post("/change-password", status_code=status.HTTP_204_NO_CONTENT)
def change_password(body: schemas.PasswordChange, user: models.User = Depends(get_current_user),
                    db: Session = Depends(get_db)) -> None:
    if not verify_password(body.current_password, user.hashed_password):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "current password is incorrect")
    problems = validate_password(body.new_password, email=user.email, full_name=user.full_name)
    if problems:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, {"password": problems})
    user.hashed_password = hash_password(body.new_password)
    db.commit()
    get_platform().audit.record("auth.change_password", "user", actor_id=user.id, resource_id=user.id)
