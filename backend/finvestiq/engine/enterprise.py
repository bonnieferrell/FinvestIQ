"""Access control, audit, notifications, report generation, workflow orchestration and caching.

Part of the FinvestIQ engine; see ``finvestiq.engine`` for the module map.
"""

from __future__ import annotations

import datetime as _dt
import enum
import functools
import hashlib
import json
import re
import threading
import time
import uuid
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence, Union

from .assistant import (
    ReportSection,
    ResearchReport,
    company_research_report,
    explain_var,
)
from .foundations import (
    NotFoundError,
    PermissionDenied,
    ResultBase,
    ensure_int,
    logger,
    require,
    to_jsonable,
)
from .risk import (
    RiskReport,
    risk_dashboard_payload,
)
from .statements import (
    compute_ratios,
    earnings_quality,
)
from .valuation import (
    dcf_from_company,
)

# =============================================================================
# SECTION 69. ACCESS CONTROL
# =============================================================================


class Role(str, enum.Enum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    PORTFOLIO_MANAGER = "portfolio_manager"
    RISK_MANAGER = "risk_manager"
    ORG_ADMIN = "org_admin"
    SUPER_ADMIN = "super_admin"


class Permission(str, enum.Enum):
    VIEW_MARKET_DATA = "market:view"
    RUN_ANALYTICS = "analytics:run"
    RUN_SIMULATIONS = "simulations:run"
    VIEW_PORTFOLIOS = "portfolios:view"
    EDIT_PORTFOLIOS = "portfolios:edit"
    DELETE_PORTFOLIOS = "portfolios:delete"
    OPTIMIZE_PORTFOLIOS = "portfolios:optimize"
    VIEW_RISK = "risk:view"
    MANAGE_RISK_LIMITS = "risk:limits"
    SAVE_ANALYSES = "analyses:save"
    VIEW_REPORTS = "reports:view"
    GENERATE_REPORTS = "reports:generate"
    USE_AI_ASSISTANT = "ai:use"
    MANAGE_USERS = "users:manage"
    MANAGE_ORGANIZATION = "org:manage"
    VIEW_AUDIT_LOG = "audit:view"
    MANAGE_PLATFORM = "platform:manage"


ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {}
_viewer = frozenset({Permission.VIEW_MARKET_DATA, Permission.VIEW_PORTFOLIOS, Permission.VIEW_REPORTS,
                     Permission.VIEW_RISK})
_analyst = _viewer | {Permission.RUN_ANALYTICS, Permission.RUN_SIMULATIONS, Permission.SAVE_ANALYSES,
                      Permission.GENERATE_REPORTS, Permission.USE_AI_ASSISTANT}
_pm = _analyst | {Permission.EDIT_PORTFOLIOS, Permission.DELETE_PORTFOLIOS, Permission.OPTIMIZE_PORTFOLIOS}
_risk = _analyst | {Permission.MANAGE_RISK_LIMITS, Permission.OPTIMIZE_PORTFOLIOS}
_org_admin = _pm | _risk | {Permission.MANAGE_USERS, Permission.MANAGE_ORGANIZATION, Permission.VIEW_AUDIT_LOG}
ROLE_PERMISSIONS.update({
    Role.VIEWER: _viewer,
    Role.ANALYST: frozenset(_analyst),
    Role.PORTFOLIO_MANAGER: frozenset(_pm),
    Role.RISK_MANAGER: frozenset(_risk),
    Role.ORG_ADMIN: frozenset(_org_admin),
    Role.SUPER_ADMIN: frozenset(Permission),
})

ROLE_HIERARCHY: dict[Role, int] = {Role.VIEWER: 10, Role.ANALYST: 20, Role.PORTFOLIO_MANAGER: 30,
                                   Role.RISK_MANAGER: 30, Role.ORG_ADMIN: 40, Role.SUPER_ADMIN: 50}


@dataclass
class Principal(ResultBase):
    """The authenticated actor making a request."""

    user_id: str
    organization_id: Optional[str]
    roles: list[Role]
    extra_permissions: list[Permission] = field(default_factory=list)
    denied_permissions: list[Permission] = field(default_factory=list)
    is_active: bool = True

    @property
    def permissions(self) -> frozenset[Permission]:
        perms: set[Permission] = set()
        for role in self.roles:
            perms |= ROLE_PERMISSIONS[Role(role)]
        perms |= set(self.extra_permissions)
        perms -= set(self.denied_permissions)
        return frozenset(perms)

    @property
    def highest_role(self) -> Role:
        return max((Role(r) for r in self.roles), key=lambda r: ROLE_HIERARCHY[r], default=Role.VIEWER)

    def has(self, permission: Union[Permission, str]) -> bool:
        return self.is_active and Permission(permission) in self.permissions


def authorize(principal: Principal, permission: Union[Permission, str], *,
              resource_org_id: Optional[str] = None, resource_owner_id: Optional[str] = None) -> None:
    """Raise :class:`PermissionDenied` unless the principal may perform the action.

    Organisation isolation is enforced: only super admins may act on
    resources that belong to another organisation.  Owners may always view
    their own resources.
    """
    if not principal.is_active:
        raise PermissionDenied("account is disabled")
    perm = Permission(permission)
    is_super = Role.SUPER_ADMIN in [Role(r) for r in principal.roles]
    if resource_org_id is not None and resource_org_id != principal.organization_id and not is_super:
        raise PermissionDenied("resource belongs to another organization")
    if resource_owner_id is not None and resource_owner_id == principal.user_id and perm.value.endswith(":view"):
        return
    if not principal.has(perm):
        raise PermissionDenied(f"missing permission '{perm.value}'",
                               details={"required": perm.value, "roles": [Role(r).value for r in principal.roles]})


def can_assign_role(actor: Principal, role: Union[Role, str]) -> bool:
    """Actors may only grant roles strictly below their own level (super admins grant anything)."""
    target = Role(role)
    if Role.SUPER_ADMIN in [Role(r) for r in actor.roles]:
        return True
    if not actor.has(Permission.MANAGE_USERS):
        return False
    return ROLE_HIERARCHY[target] < ROLE_HIERARCHY[actor.highest_role]


def requires(permission: Union[Permission, str]) -> Callable:
    """Decorator for service functions whose first argument is a Principal."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(principal: Principal, *args: Any, **kwargs: Any) -> Any:
            authorize(principal, permission)
            return func(principal, *args, **kwargs)
        wrapper.required_permission = Permission(permission)  # type: ignore[attr-defined]
        return wrapper
    return decorator


def permission_matrix() -> dict[str, list[str]]:
    """Role -> sorted permission values (for the admin dashboard)."""
    return {role.value: sorted(p.value for p in perms) for role, perms in ROLE_PERMISSIONS.items()}


_PASSWORD_RULES: list[tuple[str, str]] = [
    (r".{12,}", "at least 12 characters"),
    (r"[A-Z]", "an uppercase letter"),
    (r"[a-z]", "a lowercase letter"),
    (r"\d", "a digit"),
    (r"[^A-Za-z0-9]", "a symbol"),
]


def password_policy_violations(password: str, *, user_inputs: Sequence[str] = ()) -> list[str]:
    """List the password policy rules that a password breaks (empty when valid)."""
    problems = [f"must contain {msg}" for pattern, msg in _PASSWORD_RULES if not re.search(pattern, password or "")]
    lowered = (password or "").lower()
    for value in user_inputs:
        token = (value or "").split("@")[0].lower()
        if len(token) >= 4 and token in lowered:
            problems.append("must not contain your name or email")
            break
    if re.search(r"(.)\1{3,}", password or ""):
        problems.append("must not repeat the same character four or more times")
    common = {"password", "123456", "qwerty", "letmein", "welcome", "finvestiq"}
    if any(c in lowered for c in common):
        problems.append("must not contain a common password")
    return problems


# =============================================================================
# SECTION 70. AUDIT AND NOTIFICATIONS
# =============================================================================


@dataclass
class AuditEvent(ResultBase):
    event_id: str
    timestamp: str
    actor_id: Optional[str]
    organization_id: Optional[str]
    action: str
    resource_type: str
    resource_id: Optional[str]
    outcome: str
    ip_address: Optional[str]
    details: dict[str, Any]
    previous_hash: str
    hash: str


class AuditTrail:
    """Append-only, hash-chained audit log.

    Each event's hash covers its content and the previous event's hash, so
    any modification or deletion breaks :meth:`verify`.  Sensitive keys in
    ``details`` are redacted before storage.
    """

    SENSITIVE_KEYS = frozenset({"password", "token", "secret", "authorization", "api_key", "refresh_token",
                                "access_token", "hashed_password"})

    def __init__(self, sink: Optional[Callable[[AuditEvent], None]] = None) -> None:
        self._events: list[AuditEvent] = []
        self._lock = threading.Lock()
        self._sink = sink

    @classmethod
    def redact(cls, details: Mapping[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in details.items():
            if k.lower() in cls.SENSITIVE_KEYS:
                out[k] = "[REDACTED]"
            elif isinstance(v, Mapping):
                out[k] = cls.redact(v)
            else:
                out[k] = v
        return out

    @staticmethod
    def _digest(payload: Mapping[str, Any]) -> str:
        return hashlib.sha256(json.dumps(to_jsonable(payload), sort_keys=True).encode()).hexdigest()

    def record(self, action: str, resource_type: str, *, actor_id: Optional[str] = None,
               organization_id: Optional[str] = None, resource_id: Optional[str] = None, outcome: str = "success",
               ip_address: Optional[str] = None, details: Optional[Mapping[str, Any]] = None,
               timestamp: Optional[str] = None) -> AuditEvent:
        require(bool(action) and bool(resource_type), "action and resource type are required")
        require(outcome in {"success", "failure", "denied"}, "outcome must be success, failure or denied")
        with self._lock:
            prev = self._events[-1].hash if self._events else "0" * 64
            body = {
                "event_id": str(uuid.uuid4()),
                "timestamp": timestamp or _dt.datetime.now(_dt.timezone.utc).isoformat(),
                "actor_id": actor_id, "organization_id": organization_id, "action": action,
                "resource_type": resource_type, "resource_id": resource_id, "outcome": outcome,
                "ip_address": ip_address, "details": self.redact(details or {}), "previous_hash": prev,
            }
            event = AuditEvent(**body, hash=self._digest(body))
            self._events.append(event)
        if self._sink:
            try:
                self._sink(event)
            except Exception:  # noqa: BLE001 - sinks must never break the caller
                logger.exception("audit sink failed")
        return event

    def verify(self) -> dict[str, Any]:
        prev = "0" * 64
        for i, ev in enumerate(self._events):
            body = {k: v for k, v in ev.to_dict().items() if k != "hash"}
            if ev.previous_hash != prev or self._digest(body) != ev.hash:
                return {"valid": False, "broken_at": i, "event_id": ev.event_id}
            prev = ev.hash
        return {"valid": True, "events": len(self._events)}

    def query(self, *, actor_id: Optional[str] = None, organization_id: Optional[str] = None,
              action: Optional[str] = None, resource_type: Optional[str] = None, outcome: Optional[str] = None,
              since: Optional[str] = None, limit: int = 100) -> list[AuditEvent]:
        out = []
        for ev in reversed(self._events):
            if actor_id and ev.actor_id != actor_id:
                continue
            if organization_id and ev.organization_id != organization_id:
                continue
            if action and not ev.action.startswith(action):
                continue
            if resource_type and ev.resource_type != resource_type:
                continue
            if outcome and ev.outcome != outcome:
                continue
            if since and ev.timestamp < since:
                continue
            out.append(ev)
            if len(out) >= limit:
                break
        return out

    def summary(self) -> dict[str, Any]:
        actions = Counter(ev.action for ev in self._events)
        outcomes = Counter(ev.outcome for ev in self._events)
        return {"events": len(self._events), "by_action": dict(actions.most_common(20)),
                "by_outcome": dict(outcomes), "denied_last_100": sum(1 for ev in self._events[-100:] if ev.outcome == "denied")}

    def __len__(self) -> int:
        return len(self._events)


class NotificationChannel(str, enum.Enum):
    IN_APP = "in_app"
    EMAIL = "email"
    WEBHOOK = "webhook"


class NotificationPriority(str, enum.Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Notification(ResultBase):
    notification_id: str
    user_id: str
    title: str
    message: str
    category: str
    priority: NotificationPriority
    channels: list[NotificationChannel]
    created_at: str
    read: bool = False
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class NotificationPreferences(ResultBase):
    channels: dict[str, list[NotificationChannel]] = field(default_factory=dict)
    muted_categories: list[str] = field(default_factory=list)
    minimum_priority: NotificationPriority = NotificationPriority.LOW
    quiet_hours: Optional[tuple[int, int]] = None


_PRIORITY_ORDER = {NotificationPriority.LOW: 0, NotificationPriority.NORMAL: 1, NotificationPriority.HIGH: 2,
                   NotificationPriority.CRITICAL: 3}


class NotificationService:
    """In-process notification router with per-user preferences.

    Delivery to external channels goes through pluggable transports
    (callables) so the service is testable without an SMTP server.
    """

    def __init__(self) -> None:
        self._inbox: dict[str, list[Notification]] = defaultdict(list)
        self._prefs: dict[str, NotificationPreferences] = {}
        self._transports: dict[NotificationChannel, Callable[[Notification], None]] = {}
        self.delivery_log: list[dict[str, Any]] = []

    def register_transport(self, channel: NotificationChannel, transport: Callable[[Notification], None]) -> None:
        self._transports[NotificationChannel(channel)] = transport

    def set_preferences(self, user_id: str, prefs: NotificationPreferences) -> None:
        self._prefs[user_id] = prefs

    def preferences(self, user_id: str) -> NotificationPreferences:
        return self._prefs.get(user_id, NotificationPreferences())

    def notify(self, user_id: str, title: str, message: str, *, category: str = "general",
               priority: Union[NotificationPriority, str] = NotificationPriority.NORMAL,
               data: Optional[Mapping[str, Any]] = None, now: Optional[_dt.datetime] = None) -> Optional[Notification]:
        prio = NotificationPriority(priority)
        prefs = self.preferences(user_id)
        if category in prefs.muted_categories and prio is not NotificationPriority.CRITICAL:
            return None
        if _PRIORITY_ORDER[prio] < _PRIORITY_ORDER[NotificationPriority(prefs.minimum_priority)]:
            return None
        channels = list(prefs.channels.get(category, [NotificationChannel.IN_APP]))
        if NotificationChannel.IN_APP not in channels:
            channels.insert(0, NotificationChannel.IN_APP)
        ts = now or _dt.datetime.now(_dt.timezone.utc)
        if prefs.quiet_hours and prio is not NotificationPriority.CRITICAL:
            start, end = prefs.quiet_hours
            hour = ts.hour
            quiet = start <= hour < end if start < end else hour >= start or hour < end
            if quiet:
                channels = [NotificationChannel.IN_APP]
        note = Notification(str(uuid.uuid4()), user_id, title[:200], message[:4000], category, prio, channels,
                            ts.isoformat(), data=dict(data or {}))
        self._inbox[user_id].append(note)
        for ch in channels:
            if ch is NotificationChannel.IN_APP:
                continue
            transport = self._transports.get(ch)
            status = "skipped"
            if transport:
                try:
                    transport(note)
                    status = "delivered"
                except Exception as exc:  # noqa: BLE001
                    status = f"failed: {exc}"
            self.delivery_log.append({"notification_id": note.notification_id, "channel": ch.value, "status": status})
        return note

    def inbox(self, user_id: str, *, unread_only: bool = False, limit: int = 50) -> list[Notification]:
        items = [n for n in reversed(self._inbox.get(user_id, [])) if not (unread_only and n.read)]
        return items[:limit]

    def mark_read(self, user_id: str, notification_id: Optional[str] = None) -> int:
        count = 0
        for n in self._inbox.get(user_id, []):
            if (notification_id is None or n.notification_id == notification_id) and not n.read:
                n.read = True
                count += 1
        return count

    def unread_count(self, user_id: str) -> int:
        return sum(1 for n in self._inbox.get(user_id, []) if not n.read)

    def broadcast(self, user_ids: Iterable[str], title: str, message: str, **kwargs: Any) -> int:
        return sum(1 for uid in user_ids if self.notify(uid, title, message, **kwargs) is not None)


def risk_limit_notifications(report: RiskReport, user_ids: Sequence[str], service: NotificationService) -> int:
    """Notify portfolio stakeholders about every limit breach in a risk report."""
    sent = 0
    for breach in report.limit_breaches:
        kind = breach.get("type", "limit")
        msg = f"{report.portfolio}: {kind.replace('_', ' ')} at {breach.get('value')} breaches limit {breach.get('limit')}."
        sent += service.broadcast(user_ids, "Risk limit breach", msg, category="risk",
                                  priority=NotificationPriority.HIGH, data=breach)
    return sent


# =============================================================================
# SECTION 71. REPORT GENERATION
# =============================================================================


class ReportFormat(str, enum.Enum):
    JSON = "json"
    MARKDOWN = "markdown"
    HTML = "html"
    CSV = "csv"


def _flatten(prefix: str, value: Any, out: dict[str, Any]) -> None:
    if isinstance(value, Mapping):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (int, float)) for v in value):
        out[prefix] = ";".join(f"{v:.6g}" for v in value)
    elif isinstance(value, (list, tuple)):
        out[prefix] = json.dumps(to_jsonable(value))[:500]
    else:
        out[prefix] = value


def flatten_result(result: Any) -> dict[str, Any]:
    """Flatten a nested result into dotted keys for tabular export."""
    out: dict[str, Any] = {}
    _flatten("", to_jsonable(result), out)
    return out


def _csv_escape(value: Any) -> str:
    text = "" if value is None else str(value)
    # Neutralise spreadsheet formula injection.
    if text and text[0] in "=+-@\t\r" and not re.fullmatch(r"-?\d+(\.\d+)?(e-?\d+)?", text):
        text = "'" + text
    if any(ch in text for ch in ',"\n'):
        text = '"' + text.replace('"', '""') + '"'
    return text


def rows_to_csv(rows: Sequence[Mapping[str, Any]], columns: Optional[Sequence[str]] = None) -> str:
    """Serialise a list of dicts to CSV (formula injection safe)."""
    if not rows:
        return ""
    cols = list(columns) if columns else list(dict.fromkeys(k for r in rows for k in r))
    lines = [",".join(_csv_escape(c) for c in cols)]
    for r in rows:
        lines.append(",".join(_csv_escape(to_jsonable(r.get(c))) for c in cols))
    return "\n".join(lines) + "\n"


def render_report(content: Any, fmt: Union[ReportFormat, str] = ReportFormat.JSON, *, title: str = "FinvestIQ Report") -> str:
    """Render any analysis result into JSON, Markdown, HTML or CSV text."""
    f = ReportFormat(fmt)
    if isinstance(content, ResearchReport):
        if f is ReportFormat.MARKDOWN:
            return content.to_markdown()
        if f is ReportFormat.HTML:
            return content.to_html()
    data = to_jsonable(content)
    if f is ReportFormat.JSON:
        return json.dumps({"title": title, "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
                           "data": data}, indent=2, sort_keys=True)
    if f is ReportFormat.CSV:
        if isinstance(data, list) and data and all(isinstance(r, Mapping) for r in data):
            return rows_to_csv([flatten_result(r) for r in data])
        flat = flatten_result(data)
        return rows_to_csv([{"metric": k, "value": v} for k, v in flat.items()])
    flat = flatten_result(data)
    if f is ReportFormat.MARKDOWN:
        lines = [f"# {title}", "", "| Metric | Value |", "|---|---|"]
        for k, v in flat.items():
            shown = f"{v:,.6g}" if isinstance(v, float) else str(v)
            lines.append(f"| {k} | {shown.replace('|', '/')} |")
        return "\n".join(lines) + "\n"
    import html as _html

    rows = "".join(f"<tr><th>{_html.escape(str(k))}</th><td>{_html.escape(f'{v:,.6g}' if isinstance(v, float) else str(v))}</td></tr>"
                   for k, v in flat.items())
    return f"<section><h1>{_html.escape(title)}</h1><table>{rows}</table></section>"


@dataclass
class ReportTemplate(ResultBase):
    name: str
    sections: list[str]
    description: str = ""


REPORT_TEMPLATES: dict[str, ReportTemplate] = {
    "portfolio_risk": ReportTemplate("portfolio_risk", ["summary", "var", "drawdown", "stress", "concentration",
                                                        "exposures", "breaches"], "Daily portfolio risk pack."),
    "performance": ReportTemplate("performance", ["returns", "risk_adjusted", "benchmark", "attribution"],
                                  "Monthly performance review."),
    "company": ReportTemplate("company", ["performance", "dupont", "health", "cash_flow", "quality", "valuation"],
                              "Fundamental company analysis."),
}


def risk_report_document(report: RiskReport, fmt: Union[ReportFormat, str] = ReportFormat.MARKDOWN) -> str:
    """Render a :class:`RiskReport` as a formatted risk pack."""
    f = ReportFormat(fmt)
    if f in (ReportFormat.JSON, ReportFormat.CSV):
        return render_report(risk_dashboard_payload(report), f, title=f"Risk report: {report.portfolio}")
    sections = [
        ReportSection("Headline", " ".join(report.commentary), risk_dashboard_payload(report)["headline"]),
        ReportSection("Value at Risk", " ".join(explain_var(v) for v in report.var.values())),
        ReportSection("Drawdowns", f"Maximum drawdown {report.drawdown['max_drawdown']:.2%}, currently "
                                   f"{report.drawdown['current_drawdown']:.2%} below the peak, underwater "
                                   f"{report.drawdown['time_underwater_pct']:.0%} of the time."),
        ReportSection("Stress Tests", "; ".join(f"{s['scenario']}: {s['return']:.1%}" for s in report.stress_tests)),
        ReportSection("Limit Breaches", "None." if not report.limit_breaches else
                      "; ".join(f"{b.get('type')} {b.get('name', '')} {b.get('value')}" for b in report.limit_breaches)),
    ]
    doc = ResearchReport(title=f"Risk Report: {report.portfolio}", subject=report.portfolio,
                         generated_at=report.as_of, rating=f"{report.risk_rating} ({report.risk_score:.0f}/100)",
                         summary=report.commentary[0] if report.commentary else "", sections=sections)
    return doc.to_markdown() if f is ReportFormat.MARKDOWN else doc.to_html()


# =============================================================================
# SECTION 72. WORKFLOW ORCHESTRATION AND CACHING
# =============================================================================


class TTLCache:
    """Thread-safe LRU cache with per-entry time-to-live."""

    def __init__(self, max_size: int = 1024, ttl_seconds: float = 300.0) -> None:
        self.max_size = ensure_int(max_size, "max_size", minimum=1)
        self.ttl = float(ttl_seconds)
        self._data: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Any, default: Any = None) -> Any:
        with self._lock:
            item = self._data.get(key)
            if item is None or time.monotonic() - item[0] > self.ttl:
                if item is not None:
                    del self._data[key]
                self.misses += 1
                return default
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def set(self, key: Any, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.monotonic(), value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def invalidate(self, prefix: Optional[str] = None) -> int:
        with self._lock:
            if prefix is None:
                n = len(self._data)
                self._data.clear()
                return n
            keys = [k for k in self._data if str(k).startswith(prefix)]
            for k in keys:
                del self._data[k]
            return len(keys)

    def __len__(self) -> int:
        return len(self._data)


def cache_key(*parts: Any) -> str:
    """Stable hash key for arbitrary (JSON-able) arguments."""
    return hashlib.sha256(json.dumps(to_jsonable(parts), sort_keys=True, default=str).encode()).hexdigest()


def cached(cache: TTLCache, namespace: str) -> Callable:
    """Memoise a function in a :class:`TTLCache` keyed by its arguments."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            key = f"{namespace}:{cache_key(args, kwargs)}"
            hit = cache.get(key, _MISSING)
            if hit is not _MISSING:
                return hit
            value = func(*args, **kwargs)
            cache.set(key, value)
            return value
        return wrapper
    return decorator


_MISSING = object()


class RateLimiter:
    """Token bucket rate limiter keyed by client identifier."""

    def __init__(self, rate_per_minute: int = 120, burst: Optional[int] = None) -> None:
        self.rate = rate_per_minute / 60.0
        self.capacity = float(burst or rate_per_minute)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, cost: float = 1.0, now: Optional[float] = None) -> bool:
        t = time.monotonic() if now is None else now
        with self._lock:
            tokens, last = self._buckets.get(key, (self.capacity, t))
            tokens = min(self.capacity, tokens + (t - last) * self.rate)
            if tokens >= cost:
                self._buckets[key] = (tokens - cost, t)
                return True
            self._buckets[key] = (tokens, t)
            return False

    def retry_after(self, key: str, cost: float = 1.0) -> float:
        tokens, _ = self._buckets.get(key, (self.capacity, time.monotonic()))
        return max(0.0, (cost - tokens) / self.rate)


@dataclass
class PipelineStep:
    name: str
    func: Callable[..., Any]
    depends_on: list[str] = field(default_factory=list)
    retries: int = 0
    optional: bool = False


@dataclass
class PipelineRun(ResultBase):
    pipeline: str
    status: str
    results: dict[str, Any]
    errors: dict[str, str]
    timings_ms: dict[str, float]
    order: list[str]


class AnalysisPipeline:
    """Small DAG executor for multi-step analytics workflows.

    Each step receives the shared context plus the outputs of its
    dependencies as keyword arguments.  Failures of optional steps are
    recorded without aborting the pipeline.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.steps: dict[str, PipelineStep] = {}

    def add(self, name: str, func: Callable[..., Any], *, depends_on: Sequence[str] = (), retries: int = 0,
            optional: bool = False) -> "AnalysisPipeline":
        require(name not in self.steps, f"duplicate step '{name}'")
        self.steps[name] = PipelineStep(name, func, list(depends_on), retries, optional)
        return self

    def order(self) -> list[str]:
        indeg = {n: 0 for n in self.steps}
        for s in self.steps.values():
            for d in s.depends_on:
                require(d in self.steps, f"step '{s.name}' depends on unknown step '{d}'")
                indeg[s.name] += 1
        ready = deque(sorted(n for n, k in indeg.items() if k == 0))
        out = []
        while ready:
            n = ready.popleft()
            out.append(n)
            for s in self.steps.values():
                if n in s.depends_on:
                    indeg[s.name] -= 1
                    if indeg[s.name] == 0:
                        ready.append(s.name)
        require(len(out) == len(self.steps), "pipeline contains a cycle")
        return out

    def run(self, **context: Any) -> PipelineRun:
        results: dict[str, Any] = {}
        errors: dict[str, str] = {}
        timings: dict[str, float] = {}
        status = "success"
        order = self.order()
        for name in order:
            step = self.steps[name]
            if any(d in errors for d in step.depends_on):
                errors[name] = "skipped: dependency failed"
                continue
            kwargs = {**context, **{d: results[d] for d in step.depends_on}}
            attempt = 0
            start = time.perf_counter()
            while True:
                try:
                    results[name] = step.func(**kwargs)
                    break
                except Exception as exc:  # noqa: BLE001 - recorded in the run
                    attempt += 1
                    if attempt > step.retries:
                        errors[name] = f"{type(exc).__name__}: {exc}"
                        if not step.optional:
                            status = "failed"
                        elif status == "success":
                            status = "partial"
                        break
            timings[name] = (time.perf_counter() - start) * 1000
            if status == "failed":
                break
        return PipelineRun(self.name, status, results, errors, timings, order)


def due_diligence_pipeline() -> AnalysisPipeline:
    """Reference pipeline: statements -> ratios, quality, valuation -> report."""
    pipe = AnalysisPipeline("company_due_diligence")
    pipe.add("ratios", lambda company, **_: {r.name: r.value for r in compute_ratios(company.latest, company.previous)})
    pipe.add("quality", lambda company, **_: earnings_quality(company.latest, company.previous))
    pipe.add("valuation", lambda company, wacc_rate=0.09, **_: dcf_from_company(company, wacc_rate=wacc_rate),
             optional=True)
    pipe.add("report", lambda company, wacc_rate=0.09, ratios=None, quality=None, **_:
             company_research_report(company, wacc_rate=wacc_rate), depends_on=["ratios", "quality"])
    return pipe


class JobRegistry:
    """Tracks background analytics jobs (used by the Celery integration and API)."""

    def __init__(self) -> None:
        self._jobs: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def create(self, kind: str, owner_id: Optional[str], params: Mapping[str, Any]) -> str:
        job_id = str(uuid.uuid4())
        with self._lock:
            self._jobs[job_id] = {"job_id": job_id, "kind": kind, "owner_id": owner_id, "params": dict(params),
                                  "status": "queued", "progress": 0.0, "result": None, "error": None,
                                  "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat()}
        return job_id

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id not in self._jobs:
                raise NotFoundError(f"job '{job_id}' not found")
            self._jobs[job_id].update(fields)

    def get(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise NotFoundError(f"job '{job_id}' not found")
            return dict(self._jobs[job_id])

    def run_inline(self, job_id: str, func: Callable[[], Any]) -> dict[str, Any]:
        self.update(job_id, status="running", progress=0.1)
        try:
            self.update(job_id, status="completed", progress=1.0, result=to_jsonable(func()))
        except Exception as exc:  # noqa: BLE001
            self.update(job_id, status="failed", error=str(exc))
        return self.get(job_id)

    def list(self, owner_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(j) for j in self._jobs.values() if owner_id is None or j["owner_id"] == owner_id]
