"""Pydantic request and response models."""

from __future__ import annotations

import datetime as dt
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

SYMBOL_PATTERN = r"^[A-Za-z0-9.\-^=]{1,15}$"


class ORMModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterRequest(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=12, max_length=128)
    organization_name: Optional[str] = Field(default=None, min_length=2, max_length=120)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(ORMModel):
    id: str
    email: str
    full_name: str
    role: str
    is_active: bool
    title: str
    organization_id: Optional[str]
    preferences: dict[str, Any]
    created_at: dt.datetime


class UserUpdate(BaseModel):
    full_name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    title: Optional[str] = Field(default=None, max_length=120)
    preferences: Optional[dict[str, Any]] = None


class PasswordChange(BaseModel):
    current_password: str
    new_password: str = Field(min_length=12, max_length=128)


class UserCreate(BaseModel):
    email: EmailStr
    full_name: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=12, max_length=128)
    role: str = "analyst"


class RoleChange(BaseModel):
    role: str


class OrganizationOut(ORMModel):
    id: str
    name: str
    slug: str
    plan: str
    seats: int
    created_at: dt.datetime


class HoldingIn(BaseModel):
    symbol: str = Field(pattern=SYMBOL_PATTERN)
    quantity: float
    price: float = Field(gt=0)
    cost_basis: Optional[float] = Field(default=None, ge=0)
    asset_class: str = "equity"
    sector: str = "unclassified"
    country: str = Field(default="US", min_length=2, max_length=3)
    currency: str = Field(default="USD", min_length=3, max_length=3)

    @field_validator("symbol", "currency")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()


class HoldingOut(ORMModel):
    id: str
    symbol: str
    quantity: float
    price: float
    cost_basis: Optional[float]
    asset_class: str
    sector: str
    country: str
    currency: str


class PortfolioIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=2000)
    base_currency: str = Field(default="USD", min_length=3, max_length=3)
    cash: float = 0.0
    benchmark: str = Field(default="SPY", pattern=SYMBOL_PATTERN)
    holdings: list[HoldingIn] = Field(default_factory=list, max_length=1000)


class PortfolioUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    description: Optional[str] = Field(default=None, max_length=2000)
    cash: Optional[float] = None
    benchmark: Optional[str] = Field(default=None, pattern=SYMBOL_PATTERN)


class PortfolioOut(ORMModel):
    id: str
    name: str
    description: str
    base_currency: str
    cash: float
    benchmark: str
    owner_id: str
    organization_id: Optional[str]
    holdings: list[HoldingOut]
    created_at: dt.datetime
    updated_at: dt.datetime


class OperationRequest(BaseModel):
    payload: dict[str, Any] = Field(default_factory=dict)
    use_cache: bool = True


class OperationResponse(BaseModel):
    operation: str
    result: Any
    cached: bool
    duration_ms: float
    record_id: Optional[str]
    engine_version: str


class SaveAnalysisRequest(BaseModel):
    operation: str = Field(min_length=3, max_length=80)
    kind: str = Field(min_length=2, max_length=40)
    title: str = Field(min_length=1, max_length=200)
    parameters: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list, max_length=10)
    shared: bool = False


class SavedAnalysisOut(ORMModel):
    id: str
    owner_id: str
    kind: str
    operation: str
    title: str
    parameters: dict[str, Any]
    result: Any
    tags: list[str]
    shared: bool
    created_at: dt.datetime


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1000)


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500_000)
    company: Optional[str] = None


class NotificationOut(ORMModel):
    id: str
    title: str
    message: str
    category: str
    priority: str
    read: bool
    data: dict[str, Any]
    created_at: dt.datetime


class AlertRuleIn(BaseModel):
    symbol: str = Field(pattern=SYMBOL_PATTERN)
    metric: str
    operator: str
    threshold: float = 0.0
    reference_metric: Optional[str] = None
    note: str = Field(default="", max_length=280)


class AlertRuleOut(ORMModel):
    id: str
    symbol: str
    metric: str
    operator: str
    threshold: float
    reference_metric: Optional[str]
    active: bool
    note: str
    last_triggered: Optional[dt.datetime]


class WatchlistIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    symbols: list[str] = Field(default_factory=list, max_length=500)


class WatchlistOut(ORMModel):
    id: str
    name: str
    symbols: list[str]
    created_at: dt.datetime


class ReportRequest(BaseModel):
    report_type: str = Field(pattern=r"^(market|portfolio|company)$")
    symbol: Optional[str] = Field(default=None, pattern=SYMBOL_PATTERN)
    portfolio_id: Optional[str] = None
    format: str = Field(default="markdown", pattern=r"^(json|markdown|html|csv)$")


class ScheduleIn(BaseModel):
    report_type: str = Field(pattern=r"^(market|portfolio)$")
    cron: str = Field(min_length=5, max_length=60)
    parameters: dict[str, Any] = Field(default_factory=dict)
    recipients: list[EmailStr] = Field(default_factory=list, max_length=20)
    format: str = Field(default="markdown", pattern=r"^(json|markdown|html|csv)$")


class AuditLogOut(ORMModel):
    id: str
    timestamp: dt.datetime
    actor_id: Optional[str]
    action: str
    resource_type: str
    resource_id: Optional[str]
    outcome: str
    details: dict[str, Any]


class ErrorResponse(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: Optional[str] = None
