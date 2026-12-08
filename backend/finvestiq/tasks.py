"""Celery application and background tasks (heavy analytics, alerts, scheduled reports)."""

from __future__ import annotations

from typing import Any

from celery import Celery

from .config import get_settings
from .core import Principal, Role, get_platform

settings = get_settings()
celery_app = Celery("finvestiq", broker=settings.celery_broker_url, backend=settings.celery_result_backend)
celery_app.conf.update(task_serializer="json", result_serializer="json", accept_content=["json"], timezone="UTC",
                       task_always_eager=settings.celery_eager, task_acks_late=True, worker_prefetch_multiplier=1,
                       task_time_limit=600, task_soft_time_limit=540,
                       beat_schedule={"evaluate-alerts": {"task": "finvestiq.tasks.evaluate_alerts", "schedule": 300.0},
                                      "scheduled-reports": {"task": "finvestiq.tasks.run_scheduled_reports", "schedule": 60.0}})


@celery_app.task(name="finvestiq.tasks.run_operation", bind=True, max_retries=2)
def run_operation(self, name: str, payload: dict[str, Any], user_id: str, organization_id: str | None, role: str) -> dict:
    """Execute a heavy analytics operation outside the request cycle."""
    principal = Principal(user_id, organization_id, [Role(role)])
    return get_platform().run(name, payload, principal).to_dict()


@celery_app.task(name="finvestiq.tasks.evaluate_alerts")
def evaluate_alerts() -> int:
    return len(get_platform().run_alerts())


@celery_app.task(name="finvestiq.tasks.run_scheduled_reports")
def run_scheduled_reports() -> int:
    return len(get_platform().run_scheduled_reports())
