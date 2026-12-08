"""User profiles, organisation membership and administration."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .. import models, schemas
from ..core import ROLE_HIERARCHY, Permission, Principal, Role, can_assign_role, get_platform, permission_matrix
from ..database import get_db
from ..deps import get_current_user, require_permission
from ..security import hash_password, validate_password

router = APIRouter(tags=["users"])


@router.patch("/users/me", response_model=schemas.UserOut)
def update_me(body: schemas.UserUpdate, user: models.User = Depends(get_current_user), db: Session = Depends(get_db)) -> models.User:
    for key, value in body.model_dump(exclude_none=True).items():
        setattr(user, key, value)
    db.commit()
    get_platform().audit.record("user.update_profile", "user", actor_id=user.id, resource_id=user.id)
    return user


@router.get("/organizations/me", response_model=schemas.OrganizationOut)
def my_organization(user: models.User = Depends(get_current_user), db: Session = Depends(get_db)) -> models.Organization:
    if user.organization_id is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "you are not part of an organization")
    return db.get(models.Organization, user.organization_id)


@router.get("/organizations/me/members", response_model=list[schemas.UserOut])
def members(principal: Principal = Depends(require_permission(Permission.MANAGE_USERS)),
            db: Session = Depends(get_db)) -> list[models.User]:
    return list(db.scalars(select(models.User).where(models.User.organization_id == principal.organization_id)
                           .order_by(models.User.created_at)))


@router.post("/organizations/me/members", response_model=schemas.UserOut, status_code=status.HTTP_201_CREATED)
def add_member(body: schemas.UserCreate, principal: Principal = Depends(require_permission(Permission.MANAGE_USERS)),
               db: Session = Depends(get_db)) -> models.User:
    try:
        role = Role(body.role)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"unknown role '{body.role}'") from exc
    if not can_assign_role(principal, role):
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"cannot assign role '{role.value}'")
    org = db.get(models.Organization, principal.organization_id)
    if org is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "organization not found")
    used = db.scalar(select(func.count()).select_from(models.User).where(
        models.User.organization_id == org.id, models.User.is_active.is_(True)))
    if used >= org.seats:
        raise HTTPException(status.HTTP_409_CONFLICT, "organization has no free seats")
    if db.scalar(select(models.User).where(models.User.email == body.email.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT, "email is already registered")
    problems = validate_password(body.password, email=body.email, full_name=body.full_name)
    if problems:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, {"password": problems})
    user = models.User(email=body.email.lower(), full_name=body.full_name, hashed_password=hash_password(body.password),
                       role=role.value, organization_id=org.id)
    db.add(user)
    db.commit()
    get_platform().audit.record("user.create", "user", actor_id=principal.user_id, organization_id=org.id, resource_id=user.id,
                                details={"role": role.value})
    return user


@router.put("/organizations/me/members/{user_id}/role", response_model=schemas.UserOut)
def change_role(user_id: str, body: schemas.RoleChange, principal: Principal = Depends(require_permission(Permission.MANAGE_USERS)),
                db: Session = Depends(get_db)) -> models.User:
    target = db.get(models.User, user_id)
    if target is None or target.organization_id != principal.organization_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found")
    try:
        role = Role(body.role)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"unknown role '{body.role}'") from exc
    if target.id == principal.user_id or not can_assign_role(principal, role) or \
            ROLE_HIERARCHY[Role(target.role)] >= ROLE_HIERARCHY[principal.highest_role]:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "insufficient privileges to change this role")
    old = target.role
    target.role = role.value
    db.commit()
    get_platform().audit.record("user.role_change", "user", actor_id=principal.user_id, resource_id=user_id,
                                details={"from": old, "to": role.value})
    return target


@router.delete("/organizations/me/members/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def deactivate(user_id: str, principal: Principal = Depends(require_permission(Permission.MANAGE_USERS)),
               db: Session = Depends(get_db)) -> None:
    target = db.get(models.User, user_id)
    if target is None or target.organization_id != principal.organization_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "user not found")
    if target.id == principal.user_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "you cannot deactivate yourself")
    target.is_active = False
    db.commit()
    get_platform().audit.record("user.deactivate", "user", actor_id=principal.user_id, resource_id=user_id)


@router.get("/admin/permissions")
def permissions(_: Principal = Depends(require_permission(Permission.MANAGE_USERS))) -> dict:
    return permission_matrix()


@router.get("/admin/dashboard")
def admin_dashboard(principal: Principal = Depends(require_permission(Permission.VIEW_AUDIT_LOG)),
                    db: Session = Depends(get_db)) -> dict:
    platform = get_platform()
    users = db.scalars(select(models.User).where(models.User.organization_id == principal.organization_id)).all()
    portfolios = db.scalar(select(func.count()).select_from(models.PortfolioRecord)
                           .where(models.PortfolioRecord.organization_id == principal.organization_id))
    by_role: dict[str, int] = {}
    for u in users:
        by_role[u.role] = by_role.get(u.role, 0) + 1
    return {"users": {"total": len(users), "active": sum(u.is_active for u in users), "by_role": by_role},
            "portfolios": portfolios, "platform": platform.health(), "metrics": platform.metrics(),
            "audit": platform.audit.summary()}


@router.get("/admin/audit-logs")
def audit_logs(action: str | None = Query(default=None, max_length=80), limit: int = Query(default=100, le=500),
               principal: Principal = Depends(require_permission(Permission.VIEW_AUDIT_LOG))) -> list[dict]:
    events = get_platform().audit.query(organization_id=principal.organization_id if Role.SUPER_ADMIN not in principal.roles else None,
                                        action=action, limit=limit)
    return [e.to_dict() for e in events]
