"""API для Telegram MiniApp и Desktop: состояние, метрики, команды боту, WebSocket.

Всё, что меняет бота (команды, настройки,
ключи), требует сессии из входа через Telegram (backend/bitbot/api/auth.py) или
X-API-Key. Без настроенного входа управление выключено: дашборд без ключа
открыт любому, кто до него достучится, и PANIC не должен быть доступен так.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import re
import secrets
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import JSONResponse
from starlette.requests import HTTPConnection

from bitbot.adapters.sentiment import telegram_login
from bitbot.adapters.telegram.access import SIGNIN, bot_link
from bitbot.api import auth, data
from bitbot.config import ai_providers, keys, registry
from bitbot.config import secrets as secrets_store
from bitbot.config.runtime import RISK_PRESETS, RuntimeConfig
from bitbot.config.runtime.presets import default_pick
from bitbot.config.settings import STABLECOIN_BASES, Config
from bitbot.domain import strategies
from bitbot.domain.types import is_trusted
from bitbot.ops import diagnose, emergency, reports
from bitbot.ops import jobs as background_jobs
from bitbot.research import ai_scoreboard as ai_scoreboard_mod
from bitbot.research import meta_dataset
from bitbot.storage import ai_log, bot_bus, people

logger = logging.getLogger(__name__)


async def _owner_only(conn: HTTPConnection) -> None:
    """Данные бота видит только владелец, если вход через Telegram настроен.

    С DASHBOARD_API_KEY это уже проверил middleware. Без ключа и без входа
    дашборд открыт, как раньше (локальный запуск). /ws проверяет сессию сам.
    """
    path = conn.url.path
    if path.startswith("/api/auth/") or path == "/ws":
        return
    if os.getenv("DASHBOARD_API_KEY") or not auth.telegram_auth_configured():
        return
    if not auth.check_session(data.get_redis(), auth.bearer_token(conn.headers)):
        raise HTTPException(
            401,
            {
                "code": "unauthorized",
                "message": _signin_hint("Войдите через Telegram."),
            },
        )


def _signin_hint(default: str) -> str:
    """При запуске лаунчером вход — это ярлык, а не Telegram и не ключ на сервере."""
    if os.getenv("BITBOT_LOCAL_MODE") == "1":
        return (
            "Вы не вошли в приложение. Откройте его ярлыком BitbotBY "
            "(BitbotBY.command или BitbotBY.bat) — он войдёт сам. "
            "Или в Терминале: ./bitbot url, "
            "или пришлите боту /app в Telegram."
        )
    return default


router = APIRouter(dependencies=[Depends(_owner_only)])

PERIODS: Dict[str, Optional[timedelta]] = {
    "24h": timedelta(days=1),
    "7d": timedelta(days=7),
    "30d": timedelta(days=30),
    "all": None,
}
COMMAND_WAIT_SEC = 8.0
HEARTBEAT_SEC = 10.0
_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _err(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"error": {"code": code, "message": message}}, status_code=status
    )


def _redis_str(r: Any, key: str) -> Optional[str]:
    if r is None:
        return None
    try:
        return r.get(key)
    except Exception:
        return None


def _redis_json(r: Any, key: str) -> Optional[Dict[str, Any]]:
    try:
        val = json.loads(_redis_str(r, key) or "null")
    except ValueError:
        return None
    return val if isinstance(val, dict) else None


def _day_ref(r: Any, paper: bool) -> Optional[Dict[str, Any]]:
    """Капитал на начало UTC-суток, от которого бот считает дневной лимит убытка (RiskManager).

    Вчерашняя запись не годится: бот обновит её на первом цикле нового дня.
    """
    ref = _redis_json(r, keys.RISK_DAILY_REF_PREFIX + ("paper" if paper else "live"))
    if not ref or ref.get("date") != datetime.utcnow().date().isoformat():
        return None
    return {"date": ref["date"], "balance": ref.get("balance")}


def build_state() -> Dict[str, Any]:
    portfolio = data.redis_get(data.portfolio_key()) or {}
    r = data.get_redis()
    paper = data.paper_mode()
    positions = data.get_open_positions()
    try:
        max_pos = int(_redis_str(r, keys.MAX_POSITIONS) or Config.MAX_POSITIONS)
    except ValueError:
        max_pos = Config.MAX_POSITIONS
    return {
        "bot": {
            "alive": data.check_healthcheck(),
            "paused": _redis_str(r, keys.PAUSED) == "1",
            # Первый запуск: бот ждёт, пока владелец его настроит и включит.
            "first_run": _redis_str(r, keys.SETUP_DONE) == "0",
            # Почему ждёт кнопки «Запустить»: launch, crash, crashes; null — не ждёт.
            "hold": _redis_str(r, keys.HOLD) or None,
            "paper": paper,
            "mode": _redis_str(r, keys.MODE) or Config.MODE,
            "profile": _redis_str(r, keys.MARKET_PROFILE),
            "ai": _redis_str(r, keys.LAST_AI_PROVIDER),
        },
        "market": {
            "season": _redis_json(r, keys.SEASON_INDEX),
            "fear_greed": _redis_json(r, keys.FEAR_GREED),
        },
        # Итог последнего цикла по узлам конвейера (backend/bitbot/domain/decision/trace.py).
        "cycle": _redis_json(r, keys.LAST_CYCLE),
        # Готов ли выбранный режим решать (нет модели SAC, не допущена, AI недоступен).
        "mode_readiness": _redis_json(r, keys.MODE_READINESS),
        # Что включено и как работает наблюдение (WS, копия БД, аварийный уровень).
        "ops_status": _redis_json(r, keys.OPS_STATUS),
        # Последний пост доверенного канала: вход или почему нет (trusted_trader).
        "trusted": _redis_json(r, keys.TG_LAST_TRUSTED),
        "balance": portfolio.get("balance", Config.INITIAL_BALANCE),
        # Опора дневного лимита убытка; null — бот ещё не начал сегодняшний день.
        "day_ref": _day_ref(r, paper),
        # У сделок по каналам свои слоты — обычные они не занимают.
        "slots": {
            "used": sum(1 for p in positions if not is_trusted(p)),
            "max": max_pos,
        },
        "positions": positions,
        "timestamp": datetime.now().isoformat(),
    }


# ── Чтение ────────────────────────────────────────────────────────────────────


@router.get("/api/state")
async def get_state() -> JSONResponse:
    return JSONResponse(build_state())


@router.get("/api/positions")
async def get_positions() -> JSONResponse:
    return JSONResponse(data.get_open_positions())


@router.get("/api/metrics")
async def get_metrics(period: str = "30d") -> JSONResponse:
    if period not in PERIODS:
        return _err(400, "bad_period", "Период — один из: 24h, 7d, 30d, all.")
    delta = PERIODS[period]
    trades = data.get_closed_trades(datetime.now() - delta if delta else None)
    balance = float(
        (data.redis_get(data.portfolio_key()) or {}).get(
            "balance", Config.INITIAL_BALANCE
        )
    )
    # Баланс на начало периода = текущий минус результат периода.
    start = balance - sum(float(t["pnl"]) for t in trades)
    return JSONResponse({"period": period, **data.compute_metrics(trades, start)})


@router.get("/api/metrics/execution")
async def get_execution_metrics(period: str = "30d") -> JSONResponse:
    if period not in PERIODS:
        return _err(400, "bad_period", "Период — один из: 24h, 7d, 30d, all.")
    delta = PERIODS[period]
    rows = data.get_execution_rows(datetime.now() - delta if delta else None)
    return JSONResponse(
        {
            "period": period,
            "simulated": data.paper_mode(),
            **data.compute_execution(rows),
        }
    )


JOURNAL_LIMIT = 1000


@router.get("/api/journal")
async def get_journal(period: str = "30d") -> JSONResponse:
    if period not in PERIODS:
        return _err(400, "bad_period", "Период — один из: 24h, 7d, 30d, all.")
    delta = PERIODS[period]
    trades = data.get_journal(datetime.now() - delta if delta else None, JOURNAL_LIMIT)
    return JSONResponse({"period": period, "limit": JOURNAL_LIMIT, "trades": trades})


@router.get("/api/pnl/daily")
async def get_pnl_daily(days: int = 35) -> JSONResponse:
    days = max(1, min(days, 366))
    since = (datetime.now() - timedelta(days=days)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return JSONResponse(data.daily_pnl(data.get_closed_trades(since)))


@router.get("/api/strategies")
async def get_strategies() -> JSONResponse:
    from bitbot.domain.strategies import STRATEGY_REGISTRY  # noqa: PLC0415

    backtest: Dict[str, Dict[str, Any]] = {}
    bt_path = Path("data/backtest_results.json")
    if bt_path.exists():
        try:
            for row in json.loads(bt_path.read_text()).get("results", []):
                if isinstance(row, dict) and row.get("strategy"):
                    backtest[str(row["strategy"])] = {
                        "win_rate": float(row.get("win_rate", 0)),
                        "trades": int(row.get("total_trades", 0)),
                        "sharpe": float(row.get("sharpe_ratio", 0)),
                    }
        except (ValueError, TypeError):
            backtest = {}

    disabled: set = set()
    r = data.get_redis()
    if r is not None:
        try:
            disabled = set(r.smembers(keys.DISABLED_STRATEGIES) or [])
        except Exception:
            disabled = set()

    live: Dict[str, Dict[str, float]] = {}
    for t in data.get_closed_trades():
        s = live.setdefault(str(t["strategy"]), {"trades": 0, "wins": 0, "pnl": 0.0})
        s["trades"] += 1
        s["wins"] += 1 if float(t["pnl"]) > 0 else 0
        s["pnl"] += float(t["pnl"])

    out = []
    for name, cls in STRATEGY_REGISTRY.items():
        lv = live.get(name)
        out.append(
            {
                "name": name,
                "markets": cls.markets,
                "type": cls.market_type,
                "experimental": cls.experimental,
                "enabled": name not in disabled,
                "backtest": backtest.get(name),
                "live": (
                    {
                        "trades": int(lv["trades"]),
                        "win_rate": round(lv["wins"] / lv["trades"], 4),
                        "ev": round(lv["pnl"] / lv["trades"], 2),
                    }
                    if lv
                    else None
                ),
            }
        )
    return JSONResponse(out)


# ── Команды боту ──────────────────────────────────────────────────────────────


async def _body(request: Request) -> Dict[str, Any]:
    try:
        body = await request.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


def _control_denied(request: Request) -> Optional[JSONResponse]:
    """None — запрос может менять состояние бота; иначе готовый ответ-отказ.

    Пускаем по сессии из входа через Telegram или по X-API-Key. Если не
    настроено ни то, ни другое, управление выключено: дашборд без ключа
    открыт любому, кто до него достучится.
    """
    key = os.getenv("DASHBOARD_API_KEY", "")
    if key and hmac.compare_digest(
        request.headers.get("X-API-Key", "").encode(), key.encode()
    ):
        return None
    if auth.check_session(data.get_redis(), auth.bearer_token(request.headers)):
        return None
    if not key and not auth.telegram_auth_configured():
        return _err(
            403,
            "control_disabled",
            _signin_hint(
                "Управление из приложения выключено: подключите Telegram-бота "
                "или задайте DASHBOARD_API_KEY на сервере."
            ),
        )
    return _err(
        401,
        "unauthorized",
        _signin_hint("Войдите через Telegram, чтобы управлять ботом."),
    )


def _source(request: Request) -> str:
    client = request.headers.get("X-Client", "app")
    return client if client in ("miniapp", "desktop", "web") else "app"


async def _command(
    request: Request, type_: str, args: Optional[Dict[str, Any]] = None
) -> JSONResponse:
    denied = _control_denied(request)
    if denied is not None:
        return denied
    body = await _body(request)
    request_id = str(
        body.get("request_id") or request.headers.get("Idempotency-Key", "")
    )
    if not _REQUEST_ID.match(request_id):
        return _err(
            400,
            "request_id_required",
            "Нужен request_id — уникальный идентификатор команды (8–64 символа).",
        )
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    if not bot_bus.enqueue(r, type_, args, request_id, _source(request)):
        res = bot_bus.get_result(r, request_id)
        if res is None:
            return _err(409, "in_progress", "Эта команда уже выполняется.")
        return JSONResponse({"request_id": request_id, "status": "done", "result": res})

    deadline = time.monotonic() + COMMAND_WAIT_SEC
    while time.monotonic() < deadline:
        res = bot_bus.get_result(r, request_id)
        if res is not None:
            return JSONResponse(
                {"request_id": request_id, "status": "done", "result": res},
                status_code=200 if res.get("ok") else 422,
            )
        await asyncio.sleep(0.2)
    return JSONResponse({"request_id": request_id, "status": "queued"}, status_code=202)


@router.post("/api/bot/pause")
async def cmd_pause(request: Request) -> JSONResponse:
    return await _command(request, "pause")


@router.post("/api/bot/resume")
async def cmd_resume(request: Request) -> JSONResponse:
    return await _command(request, "resume")


@router.post("/api/bot/panic")
async def cmd_panic(request: Request) -> JSONResponse:
    return await _command(request, "panic")


@router.post("/api/jobs/{job}")
async def cmd_job(job: str, request: Request) -> JSONResponse:
    """Запуск фоновой задачи (список — bitbot.ops.jobs.JOBS)."""
    if job not in background_jobs.JOBS:
        return _err(404, "unknown_job", "Такой задачи нет.")
    body = await _body(request)
    args = {"job": job, "profile": str(body.get("profile", ""))}
    # выбор для бэктеста; допустимые значения проверяет бот
    args |= {k: body[k] for k in ("months", "coins") if k in body}
    return await _command(request, "run_job", args)


@router.get("/api/jobs")
async def jobs_status() -> JSONResponse:
    """Что идёт сейчас, прогресс и можно ли откатить модель SAC."""
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    return JSONResponse(background_jobs.status(_runtime_config(r)))


@router.post("/api/model/rollback")
async def cmd_rollback(request: Request) -> JSONResponse:
    profile = str((await _body(request)).get("profile", ""))
    return await _command(request, "rollback_model", {"profile": profile})


@router.post("/api/model/status")
async def cmd_model_status(request: Request) -> JSONResponse:
    """Модели SAC по профилям: стадия в реестре и проверка при обучении (файлы — у бота)."""
    return await _command(request, "model_status")


@router.post("/api/model/approve")
async def cmd_model_approve(request: Request) -> JSONResponse:
    """Допуск модели профиля к Paper: решение владельца, меняет то, как бот торгует."""
    body = await _body(request)
    return await _command(
        request, "approve_model", {"profile": str(body.get("profile", ""))}
    )


@router.get("/api/ai/scoreboard")
async def ai_scoreboard() -> JSONResponse:
    """Табло честности: сбываются ли прогнозы каждого AI-провайдера лучше монетки."""
    return JSONResponse(await asyncio.to_thread(ai_scoreboard_mod.read))


@router.get("/api/meta/status")
async def meta_status() -> JSONResponse:
    """Сколько сделок накоплено для мета-модели (из журнала решений)."""
    try:
        return JSONResponse(await asyncio.to_thread(meta_dataset.status))
    except Exception:  # детали — в лог, наружу — общее сообщение
        return _err(500, "report_failed", "Не удалось прочитать журнал решений.")


# ── Аварийное управление и отчёты ─────────────────────────────────────────────


@router.get("/api/emergency")
async def get_emergency() -> JSONResponse:
    """Текущий аварийный уровень (кто, когда, почему) и что делает каждый уровень."""
    state = emergency.read_state(emergency.DEFAULT_PATH)
    levels = {str(k): v for k, v in emergency.LEVEL_TEXT.items()}
    return JSONResponse({**state, "levels": levels})


@router.post("/api/emergency")
async def post_emergency(request: Request) -> JSONResponse:
    """{action: "1"…"4" | "reset", confirm}. Выполняется только с confirm: true;
    без него — шаги для подтверждения (сама команда идёт в бот через шину)."""
    denied = _control_denied(request)
    if denied is not None:
        return denied
    body = await _body(request)
    action = str(body.get("action", ""))
    level = int(emergency.read_state(emergency.DEFAULT_PATH).get("level", 0))
    step = emergency.plan(level, action)
    if not step["ok"]:
        return _err(400, step["error"]["code"], step["error"]["message"])
    if body.get("confirm") is not True:
        return JSONResponse({"preview": True, "level": level, **step})
    return await _command(request, "emergency", {"action": action, "confirm": True})


async def _report(fn: Any, *args: Any) -> JSONResponse:
    try:
        text = await asyncio.to_thread(fn, *args)
    except Exception:  # детали — в лог бота, наружу — общее сообщение
        return _err(500, "report_failed", "Не удалось построить отчёт.")
    return JSONResponse({"text": text})


@router.get("/api/reports/digest")
async def report_digest(hours: float = 24.0) -> JSONResponse:
    """Сводка по журналу решений за `hours` часов (1…720)."""
    return await _report(reports.digest_text, max(1.0, min(hours, 720.0)))


@router.get("/api/diagnose")
async def get_diagnose(days: int = 7) -> JSONResponse:
    """«Что с ботом»: простои, падения, торговля против прошлого периода, ошибки AI."""
    days = max(1, min(days, 30))
    r = data.get_redis()

    def build() -> Dict[str, Any]:
        now = datetime.now(timezone.utc)
        rc = _runtime_config(r)
        return diagnose.diagnose(
            days,
            reports.ledger_records(),
            data.get_journal(datetime.now() - timedelta(days=2 * days), 5000),
            ai_log.read(5000, now - timedelta(days=days)),
            registry.load_history(r, 200) if r is not None else [],
            ai_mode=rc is not None and rc.get_mode() in ("ai", "hybrid"),
        )

    try:
        return JSONResponse(await asyncio.to_thread(build))
    except Exception:
        logger.exception("diagnose failed")
        return _err(500, "report_failed", "Не удалось построить разбор.")


@router.get("/api/ai/log")
async def get_ai_log(limit: int = 50) -> JSONResponse:
    """Последние запросы к AI: кто ответил, что отброшено и почему."""
    return JSONResponse(await asyncio.to_thread(ai_log.read, max(1, min(limit, 200))))


@router.get("/api/ai/log/{record_id}")
async def get_ai_log_record(record_id: str) -> JSONResponse:
    """Один запрос целиком: вопрос и ответ."""
    rec = await asyncio.to_thread(ai_log.get, record_id)
    if rec is None:
        return _err(404, "not_found", "Такой записи нет: журнал хранит 30 дней.")
    return JSONResponse(rec)


@router.get("/api/reports/audit/{decision_id}")
async def report_audit(decision_id: str) -> JSONResponse:
    """Цепочка «данные → решение → исполнение → итог» по одному решению."""
    if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", decision_id):
        return _err(400, "bad_request", "Неверный идентификатор решения.")
    return await _report(reports.audit_text, decision_id)


@router.get("/api/reports/dbcheck")
async def report_dbcheck() -> JSONResponse:
    """Целостность базы сделок по снимку; боевой файл не трогается."""
    return await _report(reports.dbcheck_text)


@router.post("/api/bot/restart")
async def cmd_restart(request: Request) -> JSONResponse:
    return await _command(request, "restart")


@router.post("/api/positions/{trade_id}/close")
async def cmd_close_position(trade_id: str, request: Request) -> JSONResponse:
    body = await _body(request)
    return await _command(
        request,
        "close_position",
        {"trade_id": trade_id, "fraction": body.get("fraction", 1)},
    )


@router.patch("/api/positions/{trade_id}")
async def cmd_update_position(trade_id: str, request: Request) -> JSONResponse:
    body = await _body(request)
    args: Dict[str, Any] = {"trade_id": trade_id}
    args.update({k: body[k] for k in ("sl", "tp", "trailing") if k in body})
    if len(args) == 1:
        return _err(400, "bad_request", "Укажите sl, tp или trailing.")
    return await _command(request, "update_position", args)


@router.post("/api/signals/{signal_id}/confirm")
async def cmd_signal_confirm(signal_id: str, request: Request) -> JSONResponse:
    return await _command(
        request, "signal_answer", {"signal_id": signal_id, "confirm": True}
    )


@router.post("/api/signals/{signal_id}/reject")
async def cmd_signal_reject(signal_id: str, request: Request) -> JSONResponse:
    return await _command(
        request, "signal_answer", {"signal_id": signal_id, "confirm": False}
    )


@router.get("/api/signals/pending")
async def get_pending_signals() -> JSONResponse:
    r = data.get_redis()
    out = []
    if r is not None:
        try:
            for key in r.scan_iter(f"{keys.PENDING_SIGNAL_PREFIX}*"):
                raw = r.get(key)
                if isinstance(raw, str) and raw:
                    out.append(json.loads(raw))
        except Exception:
            out = []
    return JSONResponse(out)


@router.post("/api/account/mode")
async def cmd_account_mode(request: Request) -> JSONResponse:
    body = await _body(request)
    if not isinstance(body.get("paper"), bool):
        return _err(400, "bad_request", "Укажите paper: true или false.")
    return await _command(
        request,
        "account_mode",
        {"paper": body["paper"], "pin": str(body.get("pin", ""))},
    )


@router.get("/api/commands/{request_id}")
async def get_command(request_id: str) -> JSONResponse:
    if not _REQUEST_ID.match(request_id):
        return _err(400, "bad_request_id", "Неверный request_id.")
    r = data.get_redis()
    res = bot_bus.get_result(r, request_id) if r is not None else None
    if res is None:
        return JSONResponse(
            {"request_id": request_id, "status": "queued"}, status_code=202
        )
    return JSONResponse({"request_id": request_id, "status": "done", "result": res})


# ── Настройки (реестр backend/bitbot/config/registry.py) ────────────────────


def _runtime_config(r: Any) -> Optional[RuntimeConfig]:
    # RuntimeConfig ждёт обёртку с .redis_client, как RedisClient бота.
    return RuntimeConfig(redis_client=SimpleNamespace(redis_client=r)) if r else None


@router.get("/api/risk/presets")
async def get_risk_presets() -> JSONResponse:
    """Пресеты риска — те же, что у Telegram /risk (backend/bitbot/config/runtime.py)."""
    return JSONResponse(RISK_PRESETS)


@router.get("/api/config/schema")
async def get_config_schema() -> JSONResponse:
    return JSONResponse([s.public() for s in registry.SETTINGS])


@router.get("/api/config")
async def get_config() -> JSONResponse:
    r = data.get_redis()
    return JSONResponse(registry.current_values(Config, _runtime_config(r), r))


@router.patch("/api/config")
async def patch_config(request: Request) -> JSONResponse:
    denied = _control_denied(request)
    if denied is not None:
        return denied
    body = await _body(request)
    if not body:
        return _err(400, "bad_request", 'Передайте изменения: {"КЛЮЧ": значение}.')
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    rc = _runtime_config(r)
    before = registry.current_values(Config, rc, r)
    values, errors = registry.validate_patch(Config, body, before)
    if errors:
        return JSONResponse(
            {
                "error": {
                    "code": "invalid",
                    "message": "Изменения не сохранены — исправьте ошибки.",
                    "fields": errors,
                }
            },
            status_code=422,
        )
    result = registry.apply_patch(rc, r, values)
    registry.record_history(r, before, values)
    bot_bus.emit(r, "config.changed", {"keys": sorted(values)})
    return JSONResponse(result)


@router.get("/api/config/history")
async def config_history(request: Request, limit: int = 50) -> JSONResponse:
    """Что и когда меняли из приложения (свежие сверху)."""
    denied = _control_denied(request)
    if denied is not None:
        return denied
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    return JSONResponse(registry.load_history(r, max(1, min(limit, 200))))


# ── Быстрые настройки бота (RuntimeConfig в Redis, бот читает каждый цикл) ────

_TICKER = re.compile(r"^[A-Z0-9]{2,15}(/USDT)?$")
_ALERT_LABELS = {
    "atr_spike": "Всплеск волатильности",
    "drawdown": "Просадка",
    "daily_limit": "Дневной лимит убытка",
    "bot_stalled": "Бот перестал работать",
    "new_signal": "Новые сигналы",
    "position_open": "Открытие позиции",
    "position_close": "Закрытие позиции",
}


def _rc_or_error(
    request: Request,
) -> "tuple[Any, Any, Optional[JSONResponse]]":
    denied = _control_denied(request)
    if denied is not None:
        return None, None, denied
    r = data.get_redis()
    if r is None:
        return (
            None,
            None,
            _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен."),
        )
    return _runtime_config(r), r, None


@router.post("/api/config/reset")
async def reset_config(request: Request) -> JSONResponse:
    """«Сбросить всё»: настройки из приложения — к значениям по умолчанию."""
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    before = registry.current_values(Config, rc, r)
    rc.reset_to_defaults(strategies.experimental_names())
    changed = {
        k: v["value"]
        for k, v in registry.current_values(Config, rc, r).items()
        if v["value"] != before[k]["value"]
    }
    registry.record_history(r, before, changed)
    bot_bus.emit(
        r,
        "config.changed",
        {"keys": ["STRATEGIES", "SYMBOLS", "MARKET_PROFILE", "MODE", "AI_CHAIN"]},
    )
    hot = [k for k in changed if registry.BY_KEY[k].hot]
    return JSONResponse(
        {"applied_hot": hot, "pending_restart": [k for k in changed if k not in hot]}
    )


@router.post("/api/profile")
async def set_profile(request: Request) -> JSONResponse:
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    name = str((await _body(request)).get("name", ""))
    if not rc.apply_market_profile(name):
        return _err(400, "bad_profile", "Профиль — bluechip, altcoin или meme.")
    bot_bus.emit(r, "config.changed", {"keys": ["MARKET_PROFILE"], "profile": name})
    return JSONResponse({"profile": name})


@router.patch("/api/strategies/{name}")
async def set_strategy(name: str, request: Request) -> JSONResponse:
    from bitbot.domain.strategies import STRATEGY_REGISTRY  # noqa: PLC0415

    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    if name not in STRATEGY_REGISTRY:
        return _err(404, "unknown_strategy", "Нет такой стратегии.")
    enabled = (await _body(request)).get("enabled")
    if not isinstance(enabled, bool):
        return _err(400, "bad_request", "Укажите enabled: true или false.")
    if (name not in rc.get_disabled_strategies()) != enabled:
        rc.toggle_strategy(name)
    bot_bus.emit(r, "config.changed", {"keys": ["STRATEGIES"]})
    return JSONResponse({"name": name, "enabled": enabled})


@router.post("/api/strategies/bulk")
async def set_strategies(request: Request) -> JSONResponse:
    """«Выделить все» и «Снять все»: включает или выключает список стратегий разом."""
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    body = await _body(request)
    names, enabled = body.get("names"), body.get("enabled")
    if not isinstance(enabled, bool) or not isinstance(names, list):
        return _err(
            400, "bad_request", "Нужны names (список) и enabled (true или false)."
        )
    unknown = [n for n in names if n not in strategies.STRATEGY_REGISTRY]
    if unknown:
        return _err(404, "unknown_strategy", f"Нет такой стратегии: {unknown[0]}.")
    for name in names:
        (rc.enable_strategy if enabled else rc.disable_strategy)(name)
    bot_bus.emit(r, "config.changed", {"keys": ["STRATEGIES"]})
    return JSONResponse({"ok": True, "changed": len(names)})


@router.post("/api/strategies/reset")
async def reset_strategies(request: Request) -> JSONResponse:
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    rc.reset_strategies(strategies.experimental_names())
    bot_bus.emit(r, "config.changed", {"keys": ["STRATEGIES"]})
    return JSONResponse({"ok": True})


@router.get("/api/symbols")
async def get_symbols() -> JSONResponse:
    # builtin — стейблкоины: бот их не сканирует никогда, менять нельзя; показываем, чтобы было видно.
    builtin = sorted(STABLECOIN_BASES)
    rc = _runtime_config(data.get_redis())
    if rc is None:
        return JSONResponse({"forced": [], "excluded": [], "builtin": builtin})
    return JSONResponse(
        {
            "forced": sorted(rc.get_forced_symbols()),
            "excluded": sorted(rc.get_excluded_symbols()),
            "builtin": builtin,
        }
    )


@router.put("/api/symbols")
async def put_symbols(request: Request) -> JSONResponse:
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    body = await _body(request)
    lists: Dict[str, set] = {}
    for key in ("forced", "excluded"):
        raw = body.get(key, [])
        if not isinstance(raw, list):
            return _err(400, "bad_request", f"{key} — список тикеров.")
        norm = set()
        for item in raw:
            t = str(item).strip().upper()
            if not _TICKER.match(t):
                return _err(400, "bad_ticker", f"Неверный тикер: {item}.")
            norm.add(t if "/" in t else f"{t}/USDT")
        lists[key] = norm
    if lists["forced"] & lists["excluded"]:
        return _err(400, "conflict", "Монета не может быть сразу в обоих списках.")
    for key, getter, add, remove in (
        (
            "forced",
            rc.get_forced_symbols,
            rc.add_forced_symbol,
            rc.remove_forced_symbol,
        ),
        (
            "excluded",
            rc.get_excluded_symbols,
            rc.add_excluded_symbol,
            rc.remove_excluded_symbol,
        ),
    ):
        current = getter()
        for sym in lists[key] - current:
            add(sym)
        for sym in current - lists[key]:
            remove(sym)
    bot_bus.emit(r, "config.changed", {"keys": ["SYMBOLS"]})
    return JSONResponse({k: sorted(v) for k, v in lists.items()})


def _coins_json(rc: Any) -> Dict[str, Any]:
    return {
        p: {"pick": asdict(v), "default": asdict(default_pick(p) or v)}
        for p, v in rc.coin_picks().items()
    }


@router.get("/api/coins")
async def get_coins() -> JSONResponse:
    """Отбор монет каждого профиля: сколько, оборот, движение за сутки."""
    rc = _runtime_config(data.get_redis())
    if rc is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    return JSONResponse(_coins_json(rc))


@router.put("/api/coins")
async def put_coins(request: Request) -> JSONResponse:
    """Меняет отбор профиля; `pick: null` — вернуть заводской."""
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    body = await _body(request)
    profile, pick = str(body.get("profile", "")), body.get("pick")
    if profile not in rc.profile_ids():
        return _err(400, "bad_profile", "Профиль — bluechip, altcoin или meme.")
    if pick is None:
        rc.reset_coin_pick(profile)
    elif not isinstance(pick, dict):
        return _err(400, "bad_pick", "Отбор — набор чисел.")
    else:
        try:
            rc.set_coin_pick(profile, pick)
        except ValueError as exc:
            return _err(422, "bad_pick", str(exc))
    bot_bus.emit(r, "config.changed", {"keys": ["COINS"]})
    return JSONResponse(_coins_json(rc))


@router.post("/api/coins/preview")
async def coins_preview(request: Request) -> JSONResponse:
    body = await _body(request)
    args = {"profile": str(body.get("profile", "")), "pick": body.get("pick") or {}}
    return await _command(request, "coins_preview", args)


@router.get("/api/alerts")
async def get_alerts() -> JSONResponse:
    rc = _runtime_config(data.get_redis())
    out = []
    for kind, label in _ALERT_LABELS.items():
        out.append(
            {
                "kind": kind,
                "label": label,
                "enabled": rc.get_alert_enabled(kind) if rc else True,
                "cooldown_min": rc.get_alert_cooldown_mins(kind) if rc else 0,
                # critical — приходит всегда, даже в тихие часы (QUIET_HOURS).
                "level": rc.get_alert_level(kind) if rc else "info",
            }
        )
    return JSONResponse(out)


@router.patch("/api/alerts/{kind}")
async def set_alert(kind: str, request: Request) -> JSONResponse:
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    if kind not in _ALERT_LABELS:
        return _err(404, "unknown_alert", "Нет такого уведомления.")
    body = await _body(request)
    if "enabled" in body:
        if not isinstance(body["enabled"], bool):
            return _err(400, "bad_request", "enabled — true или false.")
        rc.set_alert_enabled(kind, body["enabled"])
    if "cooldown_min" in body:
        try:
            minutes = int(body["cooldown_min"])
        except (TypeError, ValueError):
            minutes = -1
        if not 0 <= minutes <= 1440:
            return _err(400, "bad_cooldown", "Пауза — от 0 до 1440 минут.")
        rc.set_alert_cooldown_mins(kind, minutes)
    return JSONResponse(
        {
            "kind": kind,
            "enabled": rc.get_alert_enabled(kind),
            "cooldown_min": rc.get_alert_cooldown_mins(kind),
        }
    )


_TIMEFRAMES = {"1m", "3m", "5m", "15m", "1h", "4h", "1d"}


_BYBIT_INTERVAL = {
    "1m": "1",
    "3m": "3",
    "5m": "5",
    "15m": "15",
    "1h": "60",
    "4h": "240",
    "1d": "D",
}


async def _bybit_candles(base: str, tf: str, limit: int) -> List[Dict[str, Any]]:
    """Свежие свечи с открытого API Bybit (без ключей); [] — биржа не ответила."""
    import httpx  # noqa: PLC0415 — нужен только графику

    params: Dict[str, str | int] = {
        "category": "linear",
        "symbol": f"{base}USDT",
        "interval": _BYBIT_INTERVAL[tf],
        "limit": limit,
    }
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                "https://api.bybit.com/v5/market/kline", params=params
            )
        rows = (resp.json().get("result") or {}).get("list") or []
        out = [
            {
                "time": int(x[0]) // 1000,
                "open": float(x[1]),
                "high": float(x[2]),
                "low": float(x[3]),
                "close": float(x[4]),
            }
            for x in rows
        ]
    except (httpx.HTTPError, ValueError, TypeError, IndexError, AttributeError):
        return []
    return sorted(out, key=lambda c: c["time"])  # Bybit отдаёт от новых к старым


@router.get("/api/candles")
async def get_candles(symbol: str, tf: str = "15m", limit: int = 200) -> JSONResponse:
    """Свечи для графика: живые с Bybit, а без связи — из кэша истории DataLoader.

    Живой цикл бота свечи на диск не пишет: data/cache появляется только после бэктеста
    и может быть старым, поэтому он лишь запасной путь.
    """
    base = symbol.upper().split("/")[0]
    if not re.fullmatch(r"[A-Z0-9]{2,15}", base) or tf not in _TIMEFRAMES:
        return _err(400, "bad_request", "Неверный символ или таймфрейм.")
    limit = max(10, min(limit, 1000))
    live = await _bybit_candles(base, tf, limit)
    if live:
        return JSONResponse(live)
    path = Path("data/cache") / f"{base}_USDT_{tf}.csv"
    if not path.exists():
        return JSONResponse([])
    rows = path.read_text().strip().splitlines()[1:][-limit:]
    out = []
    for line in rows:
        parts = line.split(",")
        try:
            ts, o, h, low, c = (float(x) for x in parts[1:6])
        except (ValueError, IndexError):
            continue
        out.append(
            {"time": int(ts // 1000), "open": o, "high": h, "low": low, "close": c}
        )
    return JSONResponse(out)


# Переключатели компьютера: панель кладёт запрос в общую папку data, помощник
# лаунчера на компьютере выполняет только разрешённое (cli/launcher.py, ALLOWED).
# Включить доступ с телефона отсюда нельзя — только командой на компьютере.
_LAUNCHER_DIR = Path("data")
_LAUNCHER_ALLOWED = {
    "autostart": (True, False),
    "keep_awake": (True, False),
    "phone": (False,),
}
_HELPER_FRESH = 90


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


@router.get("/api/launcher")
async def get_launcher() -> JSONResponse:
    """Флаги лаунчера (data/launcher.json): панель в Docker сама их не видит."""
    flags = _read_json(_LAUNCHER_DIR / "launcher.json")
    fresh = time.time() - float(flags.get("at") or 0) < _HELPER_FRESH
    return JSONResponse(
        {
            "local": os.getenv("BITBOT_LOCAL_MODE") == "1",
            **{k: flags.get(k) for k in ("autostart", "keep_awake", "phone", "at")},
            "helper": bool(flags.get("helper")) and fresh,
            "result": _read_json(_LAUNCHER_DIR / "launcher_result.json") or None,
        }
    )


@router.post("/api/launcher")
async def post_launcher(request: Request) -> JSONResponse:
    denied = _control_denied(request)
    if denied is not None:
        return denied
    if os.getenv("BITBOT_LOCAL_MODE") != "1":
        return _err(404, "not_local", "Бот запущен не лаунчером на этом компьютере.")
    body = await _body(request)
    setting, on = body.get("setting"), body.get("on")
    if not isinstance(on, bool) or on not in _LAUNCHER_ALLOWED.get(str(setting), ()):
        return _err(
            400, "not_allowed", "Это можно сделать только командой на компьютере."
        )
    req = {"id": secrets.token_hex(4), "setting": setting, "on": on, "at": time.time()}
    tmp = _LAUNCHER_DIR / ".launcher_request.tmp"
    tmp.write_text(json.dumps(req), encoding="utf-8")
    tmp.replace(_LAUNCHER_DIR / "launcher_request.json")  # помощник не увидит обрезок
    return JSONResponse({"id": req["id"]})


# ── AI-провайдеры (backend/bitbot/config/ai_providers.py) ───────────────────────────────────────


def _model_env(p: ai_providers.Provider) -> str:
    return os.getenv(p.model_env, "") if p.model_env else ""


def _secret(env: str) -> str:
    return (secrets_store.get_value(env) or "") if env else ""


def _ai_view(rc: Any) -> Dict[str, Any]:
    """Каталог, ключи, настройки цепочки и живые статусы — для раздела «AI».

    Значения ключей не отдаются — только есть ключ или нет.
    """
    settings = rc.get_ai_chain() if rc else {}
    pinned = rc.get_ai_provider() if rc else Config.AI_PROVIDER
    models = settings.get("models", {})
    order = [p.id for p in ai_providers.PROVIDERS]
    now = time.time()
    available: List[str] = []
    providers = []
    for pid in order:
        p = ai_providers.BY_ID[pid]
        key_set = bool(_secret(p.key_env))
        url_ok = p.kind != "openai" or bool(p.url(_secret))
        usable = key_set and url_ok
        if usable:
            available.append(pid)
        model = models.get(pid) or _model_env(p) or p.default_model
        known = p.model(model)
        until = rc.get_provider_cooldown(pid) if rc else 0.0
        source = "app" if pid in models else "env" if _model_env(p) else "catalog"
        providers.append(
            {
                "id": pid,
                "name": p.name,
                "note": p.note,
                "signup": p.signup,
                "free_tier": p.free_tier,
                "key_optional": p.key_optional,
                "url_label": p.url_label if "{}" in p.base_url else "",
                "key_set": key_set,
                "url_ok": url_ok,
                "usable": usable,
                "model": model,
                "model_source": source,
                "free": p.is_free(model),
                "strong": known.strong if known else True,
                "models": [
                    {
                        "id": m.id,
                        "free": m.free,
                        "strong": m.strong,
                        "recommended": m.recommended,
                        "tier": m.tier,
                    }
                    for m in p.models
                ],
                "verified": p.verified,
                "status": rc.get_provider_status(pid) if rc else "unknown",
                "cooldown_until": until if until > now else None,
                "calls_today": rc.get_ai_calls_today(pid) if rc else 0,
                "tokens_today": rc.get_token_usage_today(pid) if rc else 0,
            }
        )
    env_models = {p.id: _model_env(p) for p in ai_providers.PROVIDERS if _model_env(p)}
    chain = ai_providers.chain(settings, available, env_models, pinned)
    return {
        "last": rc.get_last_ai_provider() if rc else "",
        "providers": providers,
        "chain": [{"provider": pid, "model": m} for pid, m in chain],
    }


@router.get("/api/setup")
async def get_setup() -> JSONResponse:
    """Для мастера первого запуска: что уже подключено.

    Ключ считается заданным, если он есть в приложении или в окружении; значения
    не отдаются.
    """

    def has(service_id: str) -> bool:
        service = secrets_store.BY_ID[service_id]
        return all(_secret(f.env) for f in service.fields if not f.optional)

    return JSONResponse(
        {
            "keys_in_app": secrets_store.enabled(),
            "bybit": has("bybit"),
            "telegram": has("telegram"),
        }
    )


@router.get("/api/ai")
async def get_ai() -> JSONResponse:
    r = data.get_redis()
    return JSONResponse(_ai_view(_runtime_config(r) if r is not None else None))


@router.put("/api/ai/chain")
async def put_ai_chain(request: Request) -> JSONResponse:
    """Режим, порядок, включённые, модели, провайдеры без ключа — бот применит
    со следующего цикла."""
    rc, r, denied = _rc_or_error(request)
    if denied is not None:
        return denied
    try:
        rc.set_ai_chain(await _body(request))
    except ValueError as e:
        return _err(400, "bad_request", str(e))
    bot_bus.emit(r, "config.changed", {"keys": ["AI_CHAIN"]})
    return JSONResponse(_ai_view(rc))


# ── Ключи API (backend/bitbot/config/secrets.py) ──────────────────────────────


def _secrets_unavailable(request: Request) -> Optional[JSONResponse]:
    denied = _control_denied(request)
    if denied is not None:
        return denied
    if not secrets_store.enabled():
        return _err(
            503,
            "secrets_disabled",
            "Хранилище ключей выключено: задайте BITBOT_SECRETS_KEY на сервере.",
        )
    return None


def _secret_item(service_id: str) -> Dict[str, Any]:
    return next(i for i in secrets_store.public_view() if i["service"] == service_id)


@router.post("/api/secrets/telegram/chat")
async def telegram_find_chat(request: Request) -> JSONResponse:
    """Помощник: найти свой chat id по тому, кто написал боту (токен не сохраняется)."""
    denied = _control_denied(request)
    if denied is not None:
        return denied
    body = await _body(request)
    token = str(body.get("token") or "").strip() or (
        secrets_store.get_value("TELEGRAM_BOT_TOKEN") or ""
    )
    if not token:
        return _err(400, "no_token", "Сначала вставьте токен бота от @BotFather.")
    import httpx  # noqa: PLC0415

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(
                f"https://api.telegram.org/bot{token}/getUpdates",
                params={"limit": 50, "timeout": 0},
            )
    except httpx.HTTPError:
        return _err(502, "telegram_unreachable", "Telegram не ответил. Повторите.")
    if resp.status_code in (401, 404):
        return _err(400, "bad_token", "Токен не подошёл. Проверьте его в @BotFather.")
    if resp.status_code == 409:
        return _err(
            409,
            "busy",
            "Этот бот уже опрашивает другая программа (например, сервер). "
            "Узнайте chat id у @userinfobot.",
        )
    if resp.status_code != 200:
        return _err(502, "telegram_error", f"Telegram ответил {resp.status_code}.")
    code = str(body.get("code") or "").strip()
    return JSONResponse({"chats": secrets_store.telegram_chats(resp.json(), code)})


@router.get("/api/secrets")
async def get_secrets(request: Request) -> JSONResponse:
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    return JSONResponse(secrets_store.public_view())


@router.put("/api/secrets/{service_id}")
async def put_secret(service_id: str, request: Request) -> JSONResponse:
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    service = secrets_store.BY_ID.get(service_id)
    if service is None:
        return _err(404, "unknown_service", "Нет такого сервиса.")
    body = await _body(request)
    fields = body.get("fields") or {}
    model = body.get("model")
    if not isinstance(fields, dict) or (not fields and not model):
        return _err(400, "bad_request", "Передайте fields: {ИМЯ: значение} или model.")
    if model is not None and (
        not service.model_env
        or not isinstance(model, str)
        or not model.strip()
        or len(model) > 200
    ):
        return _err(400, "bad_model", "Неверное имя модели.")
    errors = secrets_store.check_input(service, fields)
    if errors:
        return JSONResponse(
            {
                "error": {
                    "code": "invalid",
                    "message": "Проверьте поля.",
                    "fields": errors,
                }
            },
            status_code=422,
        )

    facts: Dict[str, Any] = {}
    if fields:
        stored = secrets_store.load_values()
        values = {f.env: stored[f.env] for f in service.fields if f.env in stored}
        values.update({k: v.strip() for k, v in fields.items()})
        # Тестовая сеть Bybit: значение из приложения важнее окружения.
        testnet = registry.load_overrides(data.get_redis()).get(
            "TESTNET", os.getenv("TESTNET", "").lower() == "true"
        )
        status, message = await secrets_store.validate(
            service, values, testnet=bool(testnet), facts=facts
        )
        if status == "bad":
            return _err(422, "key_rejected", message)
    else:
        status, message = "ok", "Модель сохранена."

    secrets_store.save(service, fields, model, status, message, _source(request), facts)
    bot_bus.emit(
        data.get_redis(), "secret.changed", {"service": service.id, "status": status}
    )
    # Бот читает ключи при старте — новый ключ заработает после перезапуска.
    return JSONResponse({**_secret_item(service.id), "restart_required": True})


@router.post("/api/secrets/{service_id}/check")
async def check_secret(service_id: str, request: Request) -> JSONResponse:
    """Проверяет уже сохранённый ключ, не вводя его заново (например, перенесённый из .env)."""
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    service = secrets_store.BY_ID.get(service_id)
    if service is None:
        return _err(404, "unknown_service", "Нет такого сервиса.")
    stored = secrets_store.load_values()
    values = {f.env: stored[f.env] for f in service.fields if f.env in stored}
    if not values:
        return _err(400, "not_set", "Ключ не сохранён.")
    testnet = registry.load_overrides(data.get_redis()).get(
        "TESTNET", os.getenv("TESTNET", "").lower() == "true"
    )
    facts: Dict[str, Any] = {}
    status, message = await secrets_store.validate(
        service, values, testnet=bool(testnet), facts=facts
    )
    # Итог проверки сохраняем как есть, включая «не работает»: так его видно в приложении.
    secrets_store.save(service, {}, None, status, message, _source(request), facts)
    bot_bus.emit(
        data.get_redis(), "secret.changed", {"service": service.id, "status": status}
    )
    return JSONResponse(_secret_item(service.id))


_X_MAX = 200


@router.post("/api/secrets/twitter/accounts")
async def add_x_account(request: Request) -> JSONResponse:
    """Добавляет аккаунт X для бесплатного обхода (twscrape): четыре отдельных поля."""
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    body = await _body(request)
    names = ("login", "password", "email", "email_password")
    vals = {k: str(body.get(k) or "").strip() for k in names}
    errors = {k: "Заполните поле." for k, v in vals.items() if not v}
    errors.update(
        {k: "Слишком длинное значение." for k, v in vals.items() if len(v) > _X_MAX}
    )
    if vals["email"] and "@" not in vals["email"]:
        errors["email"] = "Это должен быть адрес почты."
    if errors:
        return JSONResponse(
            {
                "error": {
                    "code": "invalid",
                    "message": "Проверьте поля.",
                    "fields": errors,
                }
            },
            status_code=422,
        )
    secrets_store.x_add_account(
        vals["login"],
        vals["password"],
        vals["email"],
        vals["email_password"],
        _source(request),
    )
    item = _secret_item("twitter")
    bot_bus.emit(
        data.get_redis(),
        "secret.changed",
        {"service": "twitter", "status": item["status"]},
    )
    return JSONResponse({**item, "restart_required": True})


@router.delete("/api/secrets/twitter/accounts/{login}")
async def remove_x_account(login: str, request: Request) -> JSONResponse:
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    if not secrets_store.x_remove_account(login, _source(request)):
        return _err(404, "unknown_account", "Такого аккаунта нет.")
    item = _secret_item("twitter")
    bot_bus.emit(
        data.get_redis(),
        "secret.changed",
        {"service": "twitter", "status": item["status"]},
    )
    return JSONResponse({**item, "restart_required": True})


# ── Вход в Telegram для памп-каналов: код и облачный пароль из приложения ──────


async def _tg_step(request: Request, step: Any) -> JSONResponse:
    try:
        result = await step
    except telegram_login.LoginError as e:
        return _err(e.status, e.code, e.message)
    if result is None:
        return JSONResponse({"step": "password"})
    session, name = result
    secrets_store.tg_save_session(session, name, _source(request))
    bot_bus.emit(
        data.get_redis(), "secret.changed", {"service": "telethon", "status": "ok"}
    )
    return JSONResponse({"step": "done", **_secret_item("telethon")})


@router.post("/api/secrets/telethon/login")
async def telethon_login(request: Request) -> JSONResponse:
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    api_id, api_hash, phone = (
        secrets_store.get_value(k) or "" for k in secrets_store.TG_KEYS
    )
    if not (api_id and api_hash and phone):
        return _err(400, "no_keys", "Сначала сохраните API ID, API Hash и телефон.")
    try:
        via = await telegram_login.send_code(api_id, api_hash, phone)
    except telegram_login.LoginError as e:
        return _err(e.status, e.code, e.message)
    return JSONResponse({"step": "code", "via": via})


@router.post("/api/secrets/telethon/code")
async def telethon_code(request: Request) -> JSONResponse:
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    code = re.sub(r"\s", "", str((await _body(request)).get("code") or ""))
    if not code.isdigit() or not 4 <= len(code) <= 8:
        return _err(422, "bad_code", "Код — это цифры из сообщения Telegram.")
    return await _tg_step(request, telegram_login.submit_code(code))


@router.post("/api/secrets/telethon/password")
async def telethon_password(request: Request) -> JSONResponse:
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    password = str((await _body(request)).get("password") or "")
    if not password or len(password) > 256:
        return _err(422, "bad_password", "Введите облачный пароль Telegram.")
    return await _tg_step(request, telegram_login.submit_password(password))


@router.get("/api/secrets/telethon/status")
async def telethon_status(request: Request) -> JSONResponse:
    """Что бот делает с каналами прямо сейчас (пишет сам бот, без секретов)."""
    denied = _control_denied(request)
    if denied is not None:
        return denied
    return JSONResponse(
        _redis_json(data.get_redis(), keys.TELEGRAM_STATUS)
        or {"state": "unknown", "message": "Бот ещё не сообщал о Telegram."}
    )


@router.delete("/api/secrets/{service_id}")
async def delete_secret(service_id: str, request: Request) -> JSONResponse:
    denied = _secrets_unavailable(request)
    if denied is not None:
        return denied
    service = secrets_store.BY_ID.get(service_id)
    if service is None:
        return _err(404, "unknown_service", "Нет такого сервиса.")
    secrets_store.delete(service, _source(request))
    bot_bus.emit(
        data.get_redis(), "secret.changed", {"service": service.id, "status": "unset"}
    )
    return JSONResponse({**_secret_item(service.id), "restart_required": True})


# ── Вход: Telegram MiniApp и Desktop ──────────────────────────────────────────

_AUTH_ERRORS = {
    "bad_init_data": "Не удалось прочитать данные Telegram. "
    "Откройте приложение из бота.",
    "bad_signature": "Подпись Telegram не сходится. "
    "Откройте приложение из своего бота.",
    "expired": "Данные входа устарели. Закройте и снова откройте приложение.",
    "not_owner": "Доступ по приглашению.",
}


def _session_response(
    request: Request, r: Any, subject: str, source: str
) -> JSONResponse:
    device = auth.device_name(request.headers.get("user-agent", ""), source)
    token = auth.create_session(r, subject, source, device)
    return JSONResponse({"token": token, "expires_in": auth.SESSION_TTL})


def _telegram_session(request: Request, r: Any, tg: str, source: str) -> JSONResponse:
    """Кому принадлежит Telegram ID: админ, человек из списка или никто."""
    _, owner = auth.owner_credentials()
    if owner and tg == str(owner):
        return _session_response(request, r, tg, source)
    person = people.by_telegram(r, tg)
    if person is None:
        return _err(401, "not_owner", _AUTH_ERRORS["not_owner"])
    device = auth.device_name(request.headers.get("user-agent", ""), source)
    return JSONResponse(
        {
            "token": people.open_session(r, person, device),
            "expires_in": people.SESSION_TTL,
        }
    )


@router.post("/api/auth/telegram")
async def auth_telegram(request: Request) -> JSONResponse:
    token, owner = auth.owner_credentials()
    if not token or not owner:
        return _err(
            503,
            "auth_unconfigured",
            _signin_hint("На сервере не настроен Telegram-бот."),
        )
    body = await _body(request)
    user, code = auth.read_init_data(str(body.get("initData", "")), token)
    if user is None:
        return _err(401, code, _AUTH_ERRORS[code])
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    return _telegram_session(request, r, str(user["id"]), "miniapp")


@router.post("/api/auth/signin")
async def auth_signin_start() -> JSONResponse:
    """Вход из браузера: число на экран и ссылка на бота, где его надо выбрать."""
    r = data.get_redis()
    bot = _redis_str(r, keys.TG_BOT_NAME)
    if r is None or not bot or not auth.telegram_auth_configured():
        return _err(
            503,
            "auth_unconfigured",
            _signin_hint("Бот сейчас не на связи. Попробуйте позже."),
        )
    started = people.start_signin(r)
    if started is None:
        return _err(429, "too_many", "Слишком много входов подряд. Подождите минуту.")
    return JSONResponse(
        {
            "code": started["code"],
            "secret": started["secret"],
            "number": started["number"],
            "url": bot_link(bot, SIGNIN + started["code"]),
            "expires_in": people.SIGNIN_TTL,
        }
    )


@router.post("/api/auth/signin/check")
async def auth_signin_check(request: Request) -> JSONResponse:
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    body = await _body(request)
    result, tg = people.check_signin(
        r, str(body.get("code", "")), str(body.get("secret", ""))
    )
    if result == "pending":
        return JSONResponse({"status": "pending"})
    if result == "ok":
        return _telegram_session(request, r, tg, "web")
    return _err(
        401,
        f"signin_{result}",
        (
            "Вход отклонён. Начните заново."
            if result == "denied"
            else "Время вышло. Начните вход заново."
        ),
    )


@router.get("/api/auth/me")
async def auth_me(request: Request) -> JSONResponse:
    """Чей это вход. Человеку из списка сервер отвечает только здесь."""
    r, token = data.get_redis(), auth.bearer_token(request.headers)
    if auth.check_session(r, token):
        return JSONResponse({"role": "admin"})
    person = people.session_person(r, token)
    if person is None:
        return _err(401, "unauthorized", "Войдите ещё раз.")
    return JSONResponse(
        {
            "role": "member",
            "name": person.get("name", ""),
            "until": int(person.get("until") or 0) or None,
        }
    )


@router.post("/api/auth/desktop/request")
async def auth_desktop_request() -> JSONResponse:
    if not auth.telegram_auth_configured():
        return _err(
            503,
            "auth_unconfigured",
            _signin_hint("На сервере не настроен Telegram-бот."),
        )
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    code = auth.issue_desktop_code(r)
    if code is None:
        return _err(
            429, "too_soon", "Код уже отправлен. Новый можно запросить через 30 секунд."
        )
    sent = await auth.send_owner(
        f"🔐 Код для входа в BitbotBY Desktop: {code}\n"
        "Действует 5 минут. Если вы его не запрашивали — просто проигнорируйте."
    )
    if not sent:
        return _err(502, "send_failed", "Не удалось отправить код в Telegram.")
    return JSONResponse({"sent": True, "expires_in": auth.CODE_TTL})


@router.post("/api/auth/desktop/verify")
async def auth_desktop_verify(request: Request) -> JSONResponse:
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    body = await _body(request)
    result = auth.check_desktop_code(r, str(body.get("code", "")))
    if result == "ok":
        _, owner = auth.owner_credentials()
        return _session_response(request, r, str(owner), _source(request))
    messages = {
        "expired": "Код истёк. Запросите новый.",
        "locked": "Слишком много неверных попыток. Запросите новый код.",
        "wrong": "Неверный код.",
    }
    return _err(401, f"code_{result}", messages[result])


@router.post("/api/auth/local")
async def auth_local(request: Request) -> JSONResponse:
    """Вход по токену запуска лаунчера (только на своём компьютере, см. auth.py)."""
    r = data.get_redis()
    if r is None:
        return _err(503, "bot_unreachable", "Нет связи с ботом: Redis недоступен.")
    body = await _body(request)
    result = auth.check_local_login(
        r, str(body.get("token", "")), request.headers.get("host", "")
    )
    if result == "ok":
        return _session_response(request, r, "local", "local")
    messages = {
        "disabled": "Локальный вход выключен.",
        "host": "Локальный вход работает только по адресу localhost.",
        "locked": "Слишком много неверных попыток. Запустите лаунчер заново.",
        "wrong": "Ссылка входа не подошла или устарела. Запустите лаунчер заново "
        "или пришлите боту /app в Telegram.",
        "used": "Эта ссылка уже использована. Запустите лаунчер заново.",
    }
    return _err(
        401 if result != "disabled" else 404, f"local_{result}", messages[result]
    )


@router.get("/api/auth/profile")
async def auth_profile(request: Request) -> JSONResponse:
    """Имя, ник и фото того, кто вошёл, — из Telegram. Чужой профиль не спросить."""
    r, token = data.get_redis(), auth.bearer_token(request.headers)
    _, owner = auth.owner_credentials()
    if auth.check_session(r, token):
        tg = str(owner or "")
    else:
        person = people.session_person(r, token)
        if person is None:
            return _err(401, "unauthorized", "Войдите ещё раз.")
        tg = person["tg"]
    return JSONResponse(await asyncio.to_thread(auth.telegram_profile, r, tg))


@router.get("/api/auth/sessions")
async def auth_sessions(request: Request) -> JSONResponse:
    rows = auth.list_sessions(data.get_redis(), auth.bearer_token(request.headers))
    if not rows:
        return _err(401, "unauthorized", "Войдите ещё раз.")
    return JSONResponse(rows)


@router.delete("/api/auth/sessions")
async def auth_close_all(request: Request) -> JSONResponse:
    """Выйти на всех устройствах, включая это."""
    if not auth.close_sessions(
        data.get_redis(), auth.bearer_token(request.headers), ""
    ):
        return _err(401, "unauthorized", "Войдите ещё раз.")
    return JSONResponse({"ok": True})


@router.delete("/api/auth/sessions/{session_id}")
async def auth_close_one(session_id: str, request: Request) -> JSONResponse:
    r, token = data.get_redis(), auth.bearer_token(request.headers)
    if not auth.list_sessions(r, token):
        return _err(401, "unauthorized", "Войдите ещё раз.")
    if not auth.close_sessions(r, token, session_id):
        return _err(404, "unknown_session", "Этот вход уже закрыт.")
    return JSONResponse({"ok": True})


@router.post("/api/auth/logout")
async def auth_logout(request: Request) -> JSONResponse:
    auth.drop_session(data.get_redis(), auth.bearer_token(request.headers))
    people.close_session(data.get_redis(), auth.bearer_token(request.headers))
    return JSONResponse({"ok": True})


# ── WebSocket ─────────────────────────────────────────────────────────────────


async def _ws_authorized(ws: WebSocket) -> Optional[str]:
    """Первое сообщение — {type:"auth", token}; токен не в URL, чтобы не попал в логи.

    None — не пускать; строка — сессия, которую надо проверять и дальше (пусто —
    вход не нужен или это ключ сервера).

    token — сессия из входа через Telegram или DASHBOARD_API_KEY.
    """
    key = os.getenv("DASHBOARD_API_KEY", "")
    if not key and not auth.telegram_auth_configured():
        return ""
    try:
        msg = await asyncio.wait_for(ws.receive_json(), timeout=5)
    except Exception:
        return None
    if not isinstance(msg, dict) or msg.get("type") != "auth":
        return None
    token = str(msg.get("token", ""))
    if key and hmac.compare_digest(token.encode(), key.encode()):
        return ""
    return token if auth.check_session(data.get_redis(), token) else None


_WS_ORIGINS = {"tauri://localhost", "http://tauri.localhost", "https://tauri.localhost"}


def _ws_origin_ok(ws: WebSocket) -> bool:
    """На WebSocket не действует CORS: без этой проверки любая открытая в
    браузере страница подключится к локальному боту и прочитает события.
    Пускаем свой origin (тот же Host), десктоп Tauri и клиентов без Origin."""
    origin = ws.headers.get("origin", "")
    if not origin or origin in _WS_ORIGINS:
        return True
    netloc = origin.split("://", 1)[-1].rstrip("/").lower()
    return netloc == ws.headers.get("host", "").strip().lower()


@router.websocket("/ws")
async def ws_events(ws: WebSocket) -> None:
    if not _ws_origin_ok(ws):
        await ws.close(code=4403)
        return
    await ws.accept()
    session = await _ws_authorized(ws)
    if session is None:
        try:
            await ws.close(code=4401)
        except RuntimeError:
            pass  # клиент ушёл, не дождавшись проверки, — сокет уже закрыт
        return
    await ws.send_json({"type": "state", "ts": time.time(), "data": build_state()})

    import redis.asyncio as aioredis  # noqa: PLC0415

    ar = aioredis.Redis(
        host=os.getenv("REDIS_HOST", "localhost"),
        port=int(os.getenv("REDIS_PORT", 6379)),
        password=os.getenv("REDIS_PASSWORD") or None,
        decode_responses=True,
    )
    pubsub = ar.pubsub()

    async def pump() -> None:
        try:
            await pubsub.subscribe(keys.EVENTS)
        except Exception:
            await ws.send_json(
                {"type": "cycle", "ts": time.time(), "data": {"state": "offline"}}
            )
            return
        next_beat = 0.0
        while True:
            msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=1.0)
            if msg and msg.get("type") == "message":
                await ws.send_text(msg["data"])
            if time.monotonic() >= next_beat:
                next_beat = time.monotonic() + HEARTBEAT_SEC
                # Вход закрыли на другом устройстве — поток событий тоже кончился.
                r = data.get_redis()
                if session and r is not None and not auth.check_session(r, session):
                    await ws.close(code=4401)
                    return
                await ws.send_json(
                    {
                        "type": "heartbeat",
                        "ts": time.time(),
                        "data": {"alive": data.check_healthcheck()},
                    }
                )

    async def drain() -> None:
        # Клиент ничего не обязан слать; ждём только отключения.
        while True:
            await ws.receive_text()

    tasks = [asyncio.create_task(pump()), asyncio.create_task(drain())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except WebSocketDisconnect:
        pass
    finally:
        for t in tasks:
            t.cancel()
        try:
            # aclose() есть в redis-py ≥ 5.0.1; у старых версий — close().
            await (getattr(pubsub, "aclose", None) or pubsub.close)()
            await (getattr(ar, "aclose", None) or ar.close)()
        except Exception:
            pass
