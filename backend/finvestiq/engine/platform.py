"""FinvestIQPlatform facade: authorisation, rate limiting, caching, lineage, audit and events.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import datetime as _dt
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from .assistant import (
    market_research_report,
    portfolio_research_report,
)
from .enterprise import (
    _MISSING,
    AuditTrail,
    JobRegistry,
    NotificationService,
    Principal,
    RateLimiter,
    Role,
    TTLCache,
    authorize,
    cache_key,
    render_report,
)
from .foundations import (
    FinvestIQError,
    NotFoundError,
    PermissionDenied,
    ResultBase,
    ValidationError,
    to_jsonable,
)
from .infrastructure import (
    EngineConfig,
    EventBus,
    require_feature,
)
from .market import (
    MarketDataProvider,
    set_market_data_provider,
)
from .niche_analytics import (
    run_all_reference_checks,
)
from .portfolio import (
    Portfolio,
)
from .quant_extensions import (
    EnterpriseDirectory,
    SavedAnalysis,
)
from .registry import (
    OPERATIONS,
    OperationSpec,
    validate_payload,
)
from .research_extensions import (
    LineageTracker,
    ReportScheduler,
    ScheduledReport,
)
from .wealth_alternatives import (
    AlertEngine,
)

# =============================================================================
# SECTION 224. PLATFORM FACADE
# =============================================================================


class RateLimitExceeded(FinvestIQError):
    code = "rate_limited"


@dataclass
class OperationResult(ResultBase):
    operation: str
    result: Any
    cached: bool
    duration_ms: float
    record_id: Optional[str]
    engine_version: str


class FinvestIQPlatform:
    """Single entry point that ties the engines to enterprise services.

    ``run`` executes a registered operation for a principal and applies the
    cross-cutting concerns in one place: feature flags, authorisation, rate
    limiting, payload validation, caching, calculation lineage, audit logging
    and domain events.  The HTTP API and background workers both call it.
    """

    VERSION = "1.0.0"

    def __init__(self, config: Optional[EngineConfig] = None, *, provider: Optional[MarketDataProvider] = None,
                 rate_limit_per_minute: int = 240) -> None:
        self.config = config or EngineConfig()
        self.config.validate()
        if provider is not None:
            set_market_data_provider(provider)
        self.audit = AuditTrail()
        self.directory = EnterpriseDirectory(self.audit)
        self.notifications = NotificationService()
        self.alerts = AlertEngine(notifier=self.notifications)
        self.scheduler = ReportScheduler()
        self.jobs = JobRegistry()
        self.lineage = LineageTracker()
        self.cache = TTLCache(max_size=2048, ttl_seconds=self.config.cache_ttl_seconds)
        self.rate_limiter = RateLimiter(rate_limit_per_minute)
        self.events = EventBus()
        self.started_at = _dt.datetime.now(_dt.timezone.utc)
        self._counters: Counter = Counter()

    # ------------------------------------------------------------------ core
    def operation_spec(self, name: str) -> OperationSpec:
        spec = OPERATIONS.get(name)
        if spec is None:
            raise NotFoundError(f"unknown operation '{name}'", details={"available": sorted(OPERATIONS)[:200]})
        return spec

    def available_operations(self, principal: Optional[Principal] = None) -> list[dict[str, Any]]:
        out = []
        for spec in OPERATIONS.values():
            if spec.feature and not self.config.enabled(spec.feature):
                continue
            if principal is not None and not principal.has(spec.permission):
                continue
            out.append(spec.describe())
        return sorted(out, key=lambda d: (d["category"], d["name"]))

    def run(self, name: str, payload: Optional[Mapping[str, Any]] = None, principal: Optional[Principal] = None, *,
            client_id: Optional[str] = None, use_cache: bool = True, ip_address: Optional[str] = None) -> OperationResult:
        spec = self.operation_spec(name)
        data = dict(payload or {})
        actor = principal or Principal("system", None, [Role.SUPER_ADMIN])
        if spec.feature:
            require_feature(self.config, spec.feature)
        try:
            authorize(actor, spec.permission)
        except PermissionDenied:
            self.audit.record(f"operation.{name}", "operation", actor_id=actor.user_id,
                              organization_id=actor.organization_id, outcome="denied", ip_address=ip_address)
            raise
        key = client_id or actor.user_id
        cost = 5.0 if spec.heavy else 1.0
        if not self.rate_limiter.allow(key, cost):
            raise RateLimitExceeded("rate limit exceeded", details={"retry_after_seconds": round(self.rate_limiter.retry_after(key, cost), 2)})
        validate_payload(spec, data)
        cache_id = f"op:{name}:{cache_key(data)}"
        if use_cache and spec.cacheable:
            hit = self.cache.get(cache_id, _MISSING)
            if hit is not _MISSING:
                self._counters[f"{name}:cache_hit"] += 1
                return OperationResult(name, hit, True, 0.0, None, self.VERSION)
        t0 = time.perf_counter()
        try:
            raw, record = self.lineage.track(spec.handler, data)
        except FinvestIQError as exc:
            self._counters[f"{name}:error"] += 1
            self.audit.record(f"operation.{name}", "operation", actor_id=actor.user_id, organization_id=actor.organization_id,
                              outcome="failure", ip_address=ip_address, details={"error": exc.code})
            raise
        result = to_jsonable(raw)
        elapsed = (time.perf_counter() - t0) * 1000
        if use_cache and spec.cacheable:
            self.cache.set(cache_id, result)
        self._counters[name] += 1
        self.audit.record(f"operation.{name}", "operation", actor_id=actor.user_id, organization_id=actor.organization_id,
                          ip_address=ip_address, details={"duration_ms": round(elapsed, 2), "record_id": record.record_id})
        self.events.publish(f"analytics.{spec.category}.completed", {"operation": name, "duration_ms": elapsed}, actor.user_id)
        return OperationResult(name, result, False, elapsed, record.record_id, self.VERSION)

    def submit_job(self, name: str, payload: Mapping[str, Any], principal: Principal) -> dict[str, Any]:
        """Queue (here: run inline) a heavy operation and track it as a job."""
        spec = self.operation_spec(name)
        authorize(principal, spec.permission)
        validate_payload(spec, payload)
        job_id = self.jobs.create(name, principal.user_id, payload)
        job = self.jobs.run_inline(job_id, lambda: self.run(name, payload, principal).result)
        if job["status"] == "completed":
            self.notifications.notify(principal.user_id, "Analysis complete", f"{name} finished.", category="jobs",
                                      data={"job_id": job_id})
        return job

    # ----------------------------------------------------------- convenience
    def save_result(self, principal: Principal, kind: str, title: str, operation_result: OperationResult,
                    parameters: Mapping[str, Any], *, tags: Sequence[str] = (), shared: bool = False) -> SavedAnalysis:
        return self.directory.save_analysis(principal, kind, title, parameters, operation_result.result, tags=tags, shared=shared)

    def ask(self, question: str, principal: Optional[Principal] = None) -> dict[str, Any]:
        return self.run("ai.query", {"question": question}, principal).result

    def market_snapshot(self, principal: Optional[Principal] = None) -> dict[str, Any]:
        return self.run("market.overview", {}, principal).result

    def run_alerts(self) -> list[dict[str, Any]]:
        return self.alerts.run()

    def run_scheduled_reports(self, now: Optional[_dt.datetime] = None) -> list[dict[str, Any]]:
        def runner(s: ScheduledReport) -> str:
            if s.report_type == "market":
                rep = market_research_report(s.parameters.get("symbol", "SPY"))
            elif s.report_type == "portfolio":
                rep = portfolio_research_report(Portfolio.from_dict(s.parameters["portfolio"]))
            else:
                raise ValidationError(f"unknown scheduled report type '{s.report_type}'")
            text = render_report(rep, s.format)
            for r in s.recipients:
                self.notifications.notify(s.owner_id, f"Scheduled report: {rep.title}", f"Sent to {r}", category="reports")
            return text[:200]
        return self.scheduler.run_due(now or _dt.datetime.now(_dt.timezone.utc), runner)

    # ---------------------------------------------------------------- health
    def health(self, deep: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {"status": "ok", "version": self.VERSION, "operations": len(OPERATIONS),
                               "uptime_seconds": (_dt.datetime.now(_dt.timezone.utc) - self.started_at).total_seconds(),
                               "cache_entries": len(self.cache), "audit_events": len(self.audit),
                               "audit_chain_valid": self.audit.verify()["valid"]}
        if deep:
            checks = run_all_reference_checks()
            out["reference_checks"] = {"passed": checks["passed"], "total": checks["total"]}
            out["status"] = "ok" if checks["all_passed"] and out["audit_chain_valid"] else "degraded"
        return out

    def metrics(self) -> dict[str, Any]:
        return {"calls": dict(self._counters), "lineage": self.lineage.statistics(),
                "cache": {"hits": self.cache.hits, "misses": self.cache.misses}}


_PLATFORM: Optional[FinvestIQPlatform] = None
_PLATFORM_LOCK = threading.Lock()


def get_platform(config: Optional[EngineConfig] = None) -> FinvestIQPlatform:
    """Process-wide platform singleton (created lazily)."""
    global _PLATFORM
    with _PLATFORM_LOCK:
        if _PLATFORM is None:
            _PLATFORM = FinvestIQPlatform(config)
        return _PLATFORM


def reset_platform() -> None:
    """Drop the singleton (used by tests)."""
    global _PLATFORM
    with _PLATFORM_LOCK:
        _PLATFORM = None
