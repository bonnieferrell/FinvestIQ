"""Notifications, alerts, watchlists, reports, schedules and health endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import models, schemas
from ..core import (ALERT_METRICS, AlertOperator, CronSchedule, FinvestIQError, Permission, Principal, ReportFormat, Watchlist,
                    evaluate_rule, get_market_data_provider, get_platform, market_research_report, metric_snapshot,
                    portfolio_research_report, render_report, watchlist_overview)
from ..database import get_db
from ..deps import get_principal, require_permission
from .portfolios import _load, to_domain

router = APIRouter(tags=["platform"])


@router.get("/notifications", response_model=list[schemas.NotificationOut])
def notifications(unread_only: bool = False, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> list:
    stmt = select(models.NotificationRecord).where(models.NotificationRecord.user_id == principal.user_id)
    if unread_only:
        stmt = stmt.where(models.NotificationRecord.read.is_(False))
    return list(db.scalars(stmt.order_by(models.NotificationRecord.created_at.desc()).limit(100)))


@router.post("/notifications/read-all", status_code=status.HTTP_204_NO_CONTENT)
def read_all(principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> None:
    for n in db.scalars(select(models.NotificationRecord).where(models.NotificationRecord.user_id == principal.user_id,
                                                                models.NotificationRecord.read.is_(False))):
        n.read = True
    db.commit()


@router.get("/alerts", response_model=list[schemas.AlertRuleOut])
def list_alerts(principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> list:
    return list(db.scalars(select(models.AlertRuleRecord).where(models.AlertRuleRecord.owner_id == principal.user_id)))


@router.post("/alerts", response_model=schemas.AlertRuleOut, status_code=status.HTTP_201_CREATED)
def create_alert(body: schemas.AlertRuleIn, principal: Principal = Depends(require_permission(Permission.VIEW_MARKET_DATA)),
                 db: Session = Depends(get_db)) -> models.AlertRuleRecord:
    if body.metric not in ALERT_METRICS or (body.reference_metric and body.reference_metric not in ALERT_METRICS):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, {"allowed_metrics": list(ALERT_METRICS)})
    try:
        AlertOperator(body.operator)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, {"allowed_operators": [o.value for o in AlertOperator]}) from exc
    count = len(db.scalars(select(models.AlertRuleRecord.id).where(models.AlertRuleRecord.owner_id == principal.user_id)).all())
    if count >= 200:
        raise HTTPException(status.HTTP_409_CONFLICT, "alert rule limit reached")
    rec = models.AlertRuleRecord(owner_id=principal.user_id, **{**body.model_dump(), "symbol": body.symbol.upper()})
    db.add(rec)
    db.commit()
    return rec


@router.post("/alerts/evaluate")
def evaluate_alerts(principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> list[dict]:
    """Evaluate the caller's alert rules now and store notifications for triggered ones."""
    from ..core import AlertRule

    fired = []
    provider = get_market_data_provider()
    snapshots: dict[str, Any] = {}
    for rec in db.scalars(select(models.AlertRuleRecord).where(models.AlertRuleRecord.owner_id == principal.user_id,
                                                               models.AlertRuleRecord.active.is_(True))):
        try:
            snap = snapshots.setdefault(rec.symbol, metric_snapshot(provider.get_history(rec.symbol)))
        except FinvestIQError:
            continue
        rule = AlertRule(rec.id, rec.owner_id, rec.symbol, rec.metric, AlertOperator(rec.operator), rec.threshold, rec.reference_metric)
        triggered, value = evaluate_rule(rule, snap)
        if triggered:
            db.add(models.NotificationRecord(user_id=principal.user_id, title=f"Alert: {rec.symbol}",
                                             message=f"{rule.describe()} (now {value:,.4g})", category="alerts", priority="high",
                                             data={"rule_id": rec.id}))
            fired.append({"rule_id": rec.id, "description": rule.describe(), "value": value})
    db.commit()
    return fired


@router.delete("/alerts/{rule_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_alert(rule_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> None:
    rec = db.get(models.AlertRuleRecord, rule_id)
    if rec is None or rec.owner_id != principal.user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "alert rule not found")
    db.delete(rec)
    db.commit()


@router.get("/watchlists", response_model=list[schemas.WatchlistOut])
def watchlists(principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> list:
    return list(db.scalars(select(models.WatchlistRecord).where(models.WatchlistRecord.owner_id == principal.user_id)))


@router.post("/watchlists", response_model=schemas.WatchlistOut, status_code=status.HTTP_201_CREATED)
def create_watchlist(body: schemas.WatchlistIn, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)):
    wl = Watchlist("new", principal.user_id, body.name, [], "")
    try:
        for s in body.symbols:
            wl.add(s)
    except FinvestIQError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, exc.to_dict()) from exc
    rec = models.WatchlistRecord(owner_id=principal.user_id, name=body.name, symbols=wl.symbols)
    db.add(rec)
    db.commit()
    return rec


@router.get("/watchlists/{watchlist_id}/overview")
def watchlist_view(watchlist_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> list[dict]:
    rec = db.get(models.WatchlistRecord, watchlist_id)
    if rec is None or rec.owner_id != principal.user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "watchlist not found")
    from ..core import to_jsonable

    return to_jsonable(watchlist_overview(Watchlist(rec.id, rec.owner_id, rec.name, list(rec.symbols), "")))


@router.post("/reports")
def generate_report(body: schemas.ReportRequest, principal: Principal = Depends(require_permission(Permission.GENERATE_REPORTS)),
                    db: Session = Depends(get_db)) -> Response:
    if body.report_type == "market":
        if not body.symbol:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "symbol is required for market reports")
        report = market_research_report(body.symbol)
    elif body.report_type == "portfolio":
        if not body.portfolio_id:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "portfolio_id is required for portfolio reports")
        report = portfolio_research_report(to_domain(_load(db, body.portfolio_id, principal, Permission.VIEW_PORTFOLIOS)))
    else:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "company reports are generated via /operations/ai.research_report")
    fmt = ReportFormat(body.format)
    media = {"json": "application/json", "markdown": "text/markdown", "html": "text/html", "csv": "text/csv"}[fmt.value]
    get_platform().audit.record("report.generate", "report", actor_id=principal.user_id, details={"type": body.report_type})
    return Response(render_report(report, fmt, title=report.title), media_type=media)


@router.get("/schedules")
def list_schedules(principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> list[dict]:
    rows = db.scalars(select(models.ReportScheduleRecord).where(models.ReportScheduleRecord.owner_id == principal.user_id))
    return [{"id": r.id, "report_type": r.report_type, "cron": r.cron, "format": r.format, "active": r.active,
             "recipients": r.recipients, "parameters": r.parameters} for r in rows]


@router.post("/schedules", status_code=status.HTTP_201_CREATED)
def create_schedule(body: schemas.ScheduleIn, principal: Principal = Depends(require_permission(Permission.GENERATE_REPORTS)),
                    db: Session = Depends(get_db)) -> dict:
    from ..core import SCHEDULE_PRESETS

    expr = SCHEDULE_PRESETS.get(body.cron, body.cron)
    try:
        CronSchedule(expr)
    except FinvestIQError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, exc.to_dict()) from exc
    rec = models.ReportScheduleRecord(owner_id=principal.user_id, report_type=body.report_type, cron=expr,
                                      parameters=body.parameters, recipients=[str(r) for r in body.recipients], format=body.format)
    db.add(rec)
    db.commit()
    return {"id": rec.id, "cron": rec.cron}


@router.get("/health")
def health(deep: bool = False) -> dict:
    return get_platform().health(deep=deep)
