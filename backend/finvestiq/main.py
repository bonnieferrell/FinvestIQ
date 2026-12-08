"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import __version__
from .api import analytics, auth, platform, portfolios, users
from .config import get_settings
from .core import (
    ConvergenceError,
    FinvestIQError,
    InsufficientDataError,
    NotFoundError,
    OptimizationError,
    PermissionDenied,
    RateLimitExceeded,
    ValidationError,
)
from .database import init_db

logger = logging.getLogger("finvestiq.api")

_STATUS = {ValidationError: 422, InsufficientDataError: 422, ConvergenceError: 422, OptimizationError: 422,
           NotFoundError: 404, PermissionDenied: 403, RateLimitExceeded: 429}


def create_app() -> FastAPI:
    settings = get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.environment != "production":
            init_db()
        yield

    app = FastAPI(title="FinvestIQ API", version=__version__, lifespan=lifespan,
                  description="Advanced Financial Intelligence and Quantitative Analytics Platform",
                  docs_url="/docs", redoc_url="/redoc", openapi_url=f"{settings.api_prefix}/openapi.json")
    app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=True,
                       allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type"])

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - started) * 1000:.1f}"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        return response

    @app.exception_handler(FinvestIQError)
    async def engine_error(request: Request, exc: FinvestIQError) -> JSONResponse:
        status_code = next((code for cls, code in _STATUS.items() if isinstance(exc, cls)), 400)
        body = {**exc.to_dict(), "request_id": getattr(request.state, "request_id", None)}
        headers = {}
        if isinstance(exc, RateLimitExceeded):
            headers["Retry-After"] = str(int(exc.details.get("retry_after_seconds", 1)) + 1)
        return JSONResponse(status_code=status_code, content=body, headers=headers)

    @app.exception_handler(RequestValidationError)
    async def request_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"code": "request_validation_error", "message": "invalid request",
                                                      "details": {"errors": exc.errors()},
                                                      "request_id": getattr(request.state, "request_id", None)})

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail
        message = detail if isinstance(detail, str) else "request failed"
        details = {} if isinstance(detail, str) else {"detail": detail}
        return JSONResponse(status_code=exc.status_code, headers=exc.headers,
                            content={"code": f"http_{exc.status_code}", "message": message, "details": details,
                                     "request_id": getattr(request.state, "request_id", None)})

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception) -> JSONResponse:  # pragma: no cover - defensive
        logger.exception("unhandled error")
        return JSONResponse(status_code=500, content={"code": "internal_error", "message": "an unexpected error occurred",
                                                      "request_id": getattr(request.state, "request_id", None)})

    for module in (auth, users, portfolios, analytics, platform):
        app.include_router(module.router, prefix=settings.api_prefix)

    @app.get("/")
    def root() -> dict:
        return {"name": "FinvestIQ", "version": __version__, "docs": "/docs"}

    return app


app = create_app()
