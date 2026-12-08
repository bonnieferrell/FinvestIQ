"""Enterprise services: RBAC, audit trail, notifications, caching, rate limiting and the facade."""

import datetime as dt

import pytest

from finvestiq import core as c


def test_role_permissions_and_org_isolation():
    analyst = c.Principal("u", "org1", [c.Role.ANALYST])
    assert analyst.has(c.Permission.RUN_ANALYTICS)
    assert not analyst.has(c.Permission.MANAGE_USERS)
    with pytest.raises(c.PermissionDenied):
        c.authorize(analyst, c.Permission.VIEW_MARKET_DATA, resource_org_id="org2")
    admin = c.Principal("a", "org1", [c.Role.ORG_ADMIN])
    assert c.can_assign_role(admin, c.Role.ANALYST)
    assert not c.can_assign_role(admin, c.Role.SUPER_ADMIN)


def test_audit_chain_detects_tampering():
    trail = c.AuditTrail()
    trail.record("login", "user", actor_id="u1", details={"password": "secret"})
    trail.record("portfolio.create", "portfolio", actor_id="u1")
    assert trail.verify()["valid"]
    assert trail.query(action="login")[0].details["password"] == "[REDACTED]"
    trail._events[0].action = "tampered"
    assert not trail.verify()["valid"]


def test_notification_preferences_and_quiet_hours():
    svc = c.NotificationService()
    sent = []
    svc.register_transport(c.NotificationChannel.EMAIL, sent.append)
    svc.set_preferences("u", c.NotificationPreferences(channels={"risk": [c.NotificationChannel.EMAIL]},
                                                       muted_categories=["marketing"], quiet_hours=(22, 6)))
    assert svc.notify("u", "promo", "x", category="marketing") is None
    svc.notify("u", "risk", "breach", category="risk", now=dt.datetime(2025, 1, 1, 12))
    svc.notify("u", "risk", "night", category="risk", now=dt.datetime(2025, 1, 1, 23))
    assert len(sent) == 1 and svc.unread_count("u") == 2


def test_rate_limiter_and_cache():
    rl = c.RateLimiter(60, burst=2)
    assert rl.allow("k", now=0) and rl.allow("k", now=0) and not rl.allow("k", now=0)
    assert rl.allow("k", now=1.5)
    cache = c.TTLCache(max_size=2, ttl_seconds=60)
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)
    assert cache.get("a") is None and cache.get("c") == 3


def test_directory_seat_limits_and_sharing():
    d = c.EnterpriseDirectory()
    org = d.create_organization("Small Shop", plan="starter")
    admin = d.create_user("boss@shop.io", "Boss", org.organization_id, "org_admin")
    for i in range(4):
        d.create_user(f"a{i}@shop.io", f"A{i}", org.organization_id, "analyst", actor=admin.principal())
    with pytest.raises(c.ValidationError):
        d.create_user("extra@shop.io", "Extra", org.organization_id, "analyst", actor=admin.principal())
    analyst = next(u for u in d.users.values() if u.role is c.Role.ANALYST)
    d.save_analysis(analyst.principal(), "dcf", "Shared DCF", {}, {"v": 1}, shared=True)
    assert len(d.visible_analyses(admin.principal())) == 1


def test_platform_run_caches_audits_and_denies():
    c.reset_platform()
    p = c.get_platform()
    analyst = c.Principal("a", "o", [c.Role.ANALYST])
    viewer = c.Principal("v", "o", [c.Role.VIEWER])
    first = p.run("valuation.capital_budgeting", {"cash_flows": [-100, 60, 60], "discount_rate": 0.1}, analyst)
    second = p.run("valuation.capital_budgeting", {"cash_flows": [-100, 60, 60], "discount_rate": 0.1}, analyst)
    assert not first.cached and second.cached
    with pytest.raises(c.PermissionDenied):
        p.run("portfolio.optimize", {"symbols": ["SPY", "TLT"]}, viewer)
    with pytest.raises(c.ValidationError):
        p.run("valuation.capital_budgeting", {"cash_flows": [-1, 2], "discount_rate": 0.1, "oops": 1}, analyst)
    assert p.audit.summary()["by_outcome"]["denied"] == 1
    assert p.health(deep=True)["status"] == "ok"
    c.reset_platform()


def test_every_operation_is_documented():
    for spec in c.OPERATIONS.values():
        assert spec.description, spec.name
        assert spec.category in c.OPERATION_CATEGORIES


def test_cron_and_ledger():
    cron = c.CronSchedule("15 21 * * 1-5")
    assert cron.next_run(dt.datetime(2025, 1, 3, 22, 0)) == dt.datetime(2025, 1, 6, 21, 15)
    ledger = c.PortfolioLedger()
    ledger.add(c.Transaction("2024-01-02", "deposit", amount=10_000))
    ledger.add(c.Transaction("2024-01-03", "buy", "AAPL", 10, 150, fees=1))
    ledger.add(c.Transaction("2024-06-03", "sell", "AAPL", 4, 180, fees=1))
    val = ledger.valuation({"AAPL": 200})
    assert val["pnl_check"] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(c.ValidationError):
        ledger.add(c.Transaction("2024-07-01", "sell", "AAPL", 0, 1))


def test_production_settings_reject_development_defaults():
    import pytest as _pytest
    from pydantic import ValidationError as SettingsError

    from finvestiq.config import Settings

    with _pytest.raises(SettingsError):
        Settings(environment="production")
    ok = Settings(environment="production", secret_key="x" * 48, database_url="postgresql+psycopg://u:p@db/finvestiq",
                  celery_eager=False)
    assert ok.is_production
