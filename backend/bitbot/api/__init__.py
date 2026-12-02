"""Приложение дашборда на FastAPI — импортируй `app` для монтирования
или запуска через uvicorn."""

from __future__ import annotations

import asyncio
import hmac
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from bitbot.api import auth as _auth
from bitbot.api import data as _data
from bitbot.api import live_prices as _live_prices
from bitbot.api import watchdog as _watchdog
from bitbot.api.routers import api as _api
from bitbot.api.routers import control as _control
from bitbot.api.routers import frontend as _frontend
from bitbot.api.routers import ops as _ops
from bitbot.api.routers import people as _people
from bitbot.config.constants import FRONTEND_DIST


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    watchdog = asyncio.create_task(_watchdog.run())
    # Живые цены открытых позиций для приложения (Bybit WebSocket, только отображение).
    prices = asyncio.create_task(_live_prices.run())
    yield
    watchdog.cancel()
    prices.cancel()


# Описание API наружу не отдаём: посторонним незачем знать список маршрутов.
app = FastAPI(
    title="BitbotBY Dashboard",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
    lifespan=_lifespan,
)

# /webhook/alerts проверяет свой секрет (ALERTMANAGER_WEBHOOK_SECRET) сам.
_NO_AUTH_PATHS = {"/health", "/metrics", "/app", "/webhook/alerts"}
# Без ключа и без входа данные открыты — но только по адресу этого компьютера:
# страница чужого сайта через DNS-rebinding приходит со своим Host и не пройдёт.
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
MAX_BODY_BYTES = 1024 * 1024
# Вход в приложение — до выдачи сессии; /app/ — статика фронтенда без данных,
# MiniApp и браузер загружают её без заголовков, а данные берут из /api с сессией.
_NO_AUTH_PREFIXES = ("/api/auth/", "/app/")

# Собранный фронтенд (cd frontend && npm run build). Нет сборки — нет и /app.
_WEBAPP_DIST = FRONTEND_DIST


def _host_allowed(host_header: str) -> bool:
    extra = {
        h.strip().lower()
        for h in os.getenv("DASHBOARD_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    }
    return _auth._host_only(host_header) in (_LOCAL_HOSTS | extra)


@app.middleware("http")
async def _api_key_middleware(request: Request, call_next):
    required = os.getenv("DASHBOARD_API_KEY", "")
    path = request.url.path
    exempt = path in _NO_AUTH_PATHS or path.startswith(_NO_AUTH_PREFIXES)
    if required and not exempt:
        provided = request.headers.get("X-API-Key", "")
        if not hmac.compare_digest(provided.encode(), required.encode()) and not (
            _auth.check_session(_data.get_redis(), _auth.bearer_token(request.headers))
        ):
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
    elif (
        not required
        and not exempt
        and not _host_allowed(request.headers.get("host", ""))
        and not _auth.telegram_auth_configured()
    ):
        return JSONResponse({"error": "Forbidden host"}, status_code=403)
    return await call_next(request)


class _BodyLimit:
    """Тело запроса не больше MAX_BODY_BYTES: /api/auth/* открыты до входа."""

    def __init__(self, app) -> None:
        self.inner = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.inner(scope, receive, send)
        length = dict(scope.get("headers") or []).get(b"content-length")
        if length is not None and (
            not length.isdigit() or int(length) > MAX_BODY_BYTES
        ):
            resp = JSONResponse({"error": "Payload too large"}, status_code=413)
            return await resp(scope, receive, send)
        seen = 0

        async def limited_receive():
            nonlocal seen
            msg = await receive()
            seen += len(msg.get("body", b"") or b"")
            if seen > MAX_BODY_BYTES:  # chunked без Content-Length
                raise ValueError("request body too large")
            return msg

        return await self.inner(scope, limited_receive, send)


# Десктоп (Tauri) открывает приложение со своего origin и ходит в /api с
# заголовком Authorization — браузерному движку нужен CORS. Добавлен после
# проверки ключа, поэтому стоит снаружи: отвечает на preflight (он приходит без
# ключа) и ставит заголовки и на ответы 401. Ключ или сессия по-прежнему нужны.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "tauri://localhost",  # macOS, Linux
        "http://tauri.localhost",  # Windows
        "https://tauri.localhost",
    ],
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Client", "X-API-Key"],
    max_age=600,
)
app.add_middleware(_BodyLimit)

# Данные бота — только админу: у обоих маршрутизаторов одна и та же проверка входа.
app.include_router(_api.router, dependencies=[Depends(_control._owner_only)])
app.include_router(_control.router)
app.include_router(_people.router)
app.include_router(_ops.router)
app.include_router(_frontend.router)
if (_WEBAPP_DIST / "index.html").exists():
    app.mount("/app", StaticFiles(directory=_WEBAPP_DIST, html=True), name="webapp")
