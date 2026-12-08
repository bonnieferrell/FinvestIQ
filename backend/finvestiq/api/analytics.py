"""Generic analytics operations, saved analyses, AI assistant and market data endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import models, schemas
from ..core import ANALYSIS_KINDS, FinvestIQError, Permission, Principal, get_platform
from ..database import get_db
from ..deps import client_ip, get_principal, require_permission

router = APIRouter(tags=["analytics"])


@router.get("/operations")
def operations(category: str | None = Query(default=None, max_length=30), principal: Principal = Depends(get_principal)) -> list[dict]:
    ops = get_platform().available_operations(principal)
    return [o for o in ops if category is None or o["category"] == category]


@router.post("/operations/{name}", response_model=schemas.OperationResponse)
def run_operation(name: str, body: schemas.OperationRequest, request: Request,
                  principal: Principal = Depends(get_principal)) -> dict:
    result = get_platform().run(name, body.payload, principal, use_cache=body.use_cache, ip_address=client_ip(request))
    return result.to_dict()


@router.post("/jobs/{name}", status_code=status.HTTP_202_ACCEPTED)
def submit_job(name: str, body: schemas.OperationRequest, principal: Principal = Depends(get_principal)) -> dict:
    platform = get_platform()
    spec = platform.operation_spec(name)
    if not spec.heavy:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "only heavy operations run as jobs; call /operations instead")
    job = platform.submit_job(name, body.payload, principal)
    return {k: v for k, v in job.items() if k != "params"}


@router.get("/jobs/{job_id}")
def job_status(job_id: str, principal: Principal = Depends(get_principal)) -> dict:
    job = get_platform().jobs.get(job_id)
    if job["owner_id"] != principal.user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "job not found")
    return {k: v for k, v in job.items() if k != "params"}


@router.post("/analyses", response_model=schemas.SavedAnalysisOut, status_code=status.HTTP_201_CREATED)
def save_analysis(body: schemas.SaveAnalysisRequest, principal: Principal = Depends(require_permission(Permission.SAVE_ANALYSES)),
                  db: Session = Depends(get_db)) -> models.SavedAnalysisRecord:
    if body.kind not in ANALYSIS_KINDS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"unknown analysis kind '{body.kind}'")
    result = get_platform().run(body.operation, body.parameters, principal)
    record = models.SavedAnalysisRecord(owner_id=principal.user_id, organization_id=principal.organization_id, kind=body.kind,
                                        operation=body.operation, title=body.title, parameters=body.parameters,
                                        result=result.result, tags=[t.lower()[:30] for t in body.tags], shared=body.shared)
    db.add(record)
    db.commit()
    get_platform().audit.record("analysis.save", "analysis", actor_id=principal.user_id, resource_id=record.id,
                                details={"operation": body.operation})
    return record


@router.get("/analyses", response_model=list[schemas.SavedAnalysisOut])
def list_analyses(kind: str | None = None, tag: str | None = None, principal: Principal = Depends(get_principal),
                  db: Session = Depends(get_db)) -> list[models.SavedAnalysisRecord]:
    stmt = select(models.SavedAnalysisRecord).where(
        (models.SavedAnalysisRecord.owner_id == principal.user_id)
        | (models.SavedAnalysisRecord.shared.is_(True) & (models.SavedAnalysisRecord.organization_id == principal.organization_id)
           & models.SavedAnalysisRecord.organization_id.is_not(None)))
    if kind:
        stmt = stmt.where(models.SavedAnalysisRecord.kind == kind)
    rows = list(db.scalars(stmt.order_by(models.SavedAnalysisRecord.created_at.desc()).limit(200)))
    return [r for r in rows if tag is None or tag.lower() in r.tags]


@router.get("/analyses/{analysis_id}", response_model=schemas.SavedAnalysisOut)
def get_analysis(analysis_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> models.SavedAnalysisRecord:
    rec = db.get(models.SavedAnalysisRecord, analysis_id)
    visible = rec is not None and (rec.owner_id == principal.user_id or (rec.shared and rec.organization_id == principal.organization_id
                                                                       and rec.organization_id is not None))
    if not visible:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "analysis not found")
    return rec


@router.delete("/analyses/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_analysis(analysis_id: str, principal: Principal = Depends(get_principal), db: Session = Depends(get_db)) -> None:
    rec = db.get(models.SavedAnalysisRecord, analysis_id)
    if rec is None or rec.owner_id != principal.user_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "analysis not found")
    db.delete(rec)
    db.commit()


@router.post("/ai/query")
def ai_query(body: schemas.QueryRequest, principal: Principal = Depends(get_principal)) -> Any:
    return get_platform().run("ai.query", {"question": body.question}, principal, use_cache=False).result


@router.post("/ai/summarize")
def ai_summarize(body: schemas.TextRequest, principal: Principal = Depends(get_principal)) -> Any:
    payload = {"text": body.text}
    if body.company:
        payload["company"] = body.company
    return get_platform().run("ai.summarize_report", payload, principal).result


@router.get("/market/quote/{symbol}")
def quote(symbol: str, principal: Principal = Depends(get_principal)) -> Any:
    return get_platform().run("market.quote", {"symbol": symbol}, principal).result


@router.get("/market/history/{symbol}")
def history(symbol: str, start: str | None = None, end: str | None = None, interval: str = "1d",
            principal: Principal = Depends(get_principal)) -> Any:
    payload: dict[str, Any] = {"symbol": symbol, "interval": interval}
    if start:
        payload["start"] = start
    if end:
        payload["end"] = end
    return get_platform().run("market.history", payload, principal).result


@router.get("/market/overview")
def overview(principal: Principal = Depends(get_principal)) -> Any:
    return get_platform().run("market.overview", {}, principal).result
