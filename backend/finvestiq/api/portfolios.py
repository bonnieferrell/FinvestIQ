"""Portfolio CRUD and portfolio analytics."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .. import models, schemas
from ..core import (FinvestIQError, Holding, Permission, Portfolio, Principal, authorize, export_holdings_csv, get_platform,
                    import_holdings_csv)
from ..database import get_db
from ..deps import get_principal, require_permission

router = APIRouter(prefix="/portfolios", tags=["portfolios"])


def to_domain(record: models.PortfolioRecord) -> Portfolio:
    return Portfolio(record.name, [Holding(h.symbol, h.quantity, h.price, h.asset_class, h.sector, h.country, h.currency,
                                           h.cost_basis) for h in record.holdings], record.cash, record.base_currency)


def _load(db: Session, portfolio_id: str, principal: Principal, permission: Permission) -> models.PortfolioRecord:
    record = db.get(models.PortfolioRecord, portfolio_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "portfolio not found")
    if record.owner_id != principal.user_id:
        try:
            authorize(principal, permission, resource_org_id=record.organization_id)
        except FinvestIQError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "portfolio not found") from exc
        if record.organization_id is None or record.organization_id != principal.organization_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "portfolio not found")
    return record


@router.get("", response_model=list[schemas.PortfolioOut])
def list_portfolios(principal: Principal = Depends(require_permission(Permission.VIEW_PORTFOLIOS)),
                    db: Session = Depends(get_db)) -> list[models.PortfolioRecord]:
    stmt = select(models.PortfolioRecord).where(
        (models.PortfolioRecord.owner_id == principal.user_id)
        | ((models.PortfolioRecord.organization_id == principal.organization_id) & (models.PortfolioRecord.organization_id.is_not(None)))
    ).order_by(models.PortfolioRecord.created_at)
    return list(db.scalars(stmt))


@router.post("", response_model=schemas.PortfolioOut, status_code=status.HTTP_201_CREATED)
def create_portfolio(body: schemas.PortfolioIn, principal: Principal = Depends(require_permission(Permission.EDIT_PORTFOLIOS)),
                     db: Session = Depends(get_db)) -> models.PortfolioRecord:
    symbols = [h.symbol for h in body.holdings]
    if len(symbols) != len(set(symbols)):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "duplicate symbols in holdings")
    record = models.PortfolioRecord(name=body.name, description=body.description, base_currency=body.base_currency.upper(),
                                    cash=body.cash, benchmark=body.benchmark.upper(), owner_id=principal.user_id,
                                    organization_id=principal.organization_id,
                                    holdings=[models.HoldingRecord(**h.model_dump()) for h in body.holdings])
    db.add(record)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "a portfolio with this name already exists") from exc
    get_platform().audit.record("portfolio.create", "portfolio", actor_id=principal.user_id,
                                organization_id=principal.organization_id, resource_id=record.id)
    get_platform().events.publish("portfolio.created", {"portfolio_id": record.id}, principal.user_id)
    return record


@router.get("/{portfolio_id}", response_model=schemas.PortfolioOut)
def get_portfolio(portfolio_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> models.PortfolioRecord:
    return _load(db, portfolio_id, principal, Permission.VIEW_PORTFOLIOS)


@router.patch("/{portfolio_id}", response_model=schemas.PortfolioOut)
def update_portfolio(portfolio_id: str, body: schemas.PortfolioUpdate, principal: Principal = Depends(get_principal),
                     db: Session = Depends(get_db)) -> models.PortfolioRecord:
    record = _load(db, portfolio_id, principal, Permission.EDIT_PORTFOLIOS)
    for key, value in body.model_dump(exclude_none=True).items():
        setattr(record, key, value)
    db.commit()
    get_platform().audit.record("portfolio.update", "portfolio", actor_id=principal.user_id, resource_id=record.id)
    return record


@router.delete("/{portfolio_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_portfolio(portfolio_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> None:
    record = _load(db, portfolio_id, principal, Permission.DELETE_PORTFOLIOS)
    if record.owner_id != principal.user_id and not principal.has(Permission.DELETE_PORTFOLIOS):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "cannot delete this portfolio")
    db.delete(record)
    db.commit()
    get_platform().audit.record("portfolio.delete", "portfolio", actor_id=principal.user_id, resource_id=portfolio_id)


@router.put("/{portfolio_id}/holdings", response_model=schemas.PortfolioOut)
def replace_holdings(portfolio_id: str, holdings: list[schemas.HoldingIn], principal: Principal = Depends(get_principal),
                     db: Session = Depends(get_db)) -> models.PortfolioRecord:
    record = _load(db, portfolio_id, principal, Permission.EDIT_PORTFOLIOS)
    symbols = [h.symbol for h in holdings]
    if len(symbols) != len(set(symbols)):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "duplicate symbols in holdings")
    record.holdings.clear()
    db.flush()
    record.holdings.extend(models.HoldingRecord(**h.model_dump()) for h in holdings)
    db.commit()
    return record


@router.post("/{portfolio_id}/import", response_model=schemas.PortfolioOut)
def import_csv(portfolio_id: str, body: schemas.TextRequest, principal: Principal = Depends(get_principal),
               db: Session = Depends(get_db)) -> models.PortfolioRecord:
    record = _load(db, portfolio_id, principal, Permission.EDIT_PORTFOLIOS)
    try:
        parsed = import_holdings_csv(body.text, record.name)
    except FinvestIQError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, exc.to_dict()) from exc
    if parsed["errors"]:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, {"row_errors": parsed["errors"]})
    record.holdings.clear()
    db.flush()
    for h in parsed["portfolio"].holdings:
        record.holdings.append(models.HoldingRecord(symbol=h.symbol, quantity=h.quantity, price=h.price, cost_basis=h.cost_basis,
                                                    asset_class=h.asset_class, sector=h.sector, country=h.country,
                                                    currency=h.currency))
    record.cash = parsed["portfolio"].cash
    db.commit()
    return record


@router.get("/{portfolio_id}/export")
def export_csv(portfolio_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> Response:
    record = _load(db, portfolio_id, principal, Permission.VIEW_PORTFOLIOS)
    return Response(export_holdings_csv(to_domain(record)), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="portfolio-{record.id}.csv"'})


def _run_on_portfolio(operation: str, record: models.PortfolioRecord, principal: Principal, extra: dict | None = None) -> dict:
    port = to_domain(record)
    if not port.holdings:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "portfolio has no holdings")
    payload = {"portfolio": port.to_dict(), **(extra or {})}
    return get_platform().run(operation, payload, principal).to_dict()


@router.get("/{portfolio_id}/dashboard")
def dashboard(portfolio_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> dict:
    record = _load(db, portfolio_id, principal, Permission.VIEW_PORTFOLIOS)
    return _run_on_portfolio("portfolio.dashboard", record, principal, {"benchmark": record.benchmark})


@router.get("/{portfolio_id}/risk")
def risk(portfolio_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> dict:
    record = _load(db, portfolio_id, principal, Permission.VIEW_RISK)
    return _run_on_portfolio("risk.portfolio_report", record, principal)


@router.get("/{portfolio_id}/stress")
def stress(portfolio_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> dict:
    record = _load(db, portfolio_id, principal, Permission.VIEW_RISK)
    return _run_on_portfolio("risk.stress_test", record, principal)


@router.get("/{portfolio_id}/health")
def health_check(portfolio_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> dict:
    record = _load(db, portfolio_id, principal, Permission.VIEW_PORTFOLIOS)
    return _run_on_portfolio("portfolio.health_check", record, principal)
