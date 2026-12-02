"""
HTTP-сервер для мониторинга: GET /health (JSON) + GET /metrics (Prometheus).

Запускается как фоновая asyncio-задача через start_health_server().
Не требует новых зависимостей: fastapi и prometheus-client уже в зависимостях (backend/pyproject.toml).
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict

import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest

if TYPE_CHECKING:
    from bitbot.workers.bot import TradingBot

logger = logging.getLogger(__name__)

# Пульс для дашборда: он живёт в другом процессе (контейнере) и читает этот файл
# через общую папку data (backend/bitbot/api/data.py: check_healthcheck, порог 120 с).
HEARTBEAT_PATH = os.path.join("data", "healthcheck.txt")
HEARTBEAT_EVERY = 30


def write_heartbeat(path: str = HEARTBEAT_PATH) -> None:
    """Пишет текущее время; замена файла целиком, чтобы читатель не увидел обрезок."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(datetime.now().isoformat(timespec="seconds"))
    os.replace(tmp, path)


async def heartbeat_loop(
    path: str = HEARTBEAT_PATH, every: int = HEARTBEAT_EVERY
) -> None:
    while True:
        try:
            write_heartbeat(path)
        except OSError:
            logger.warning("Не удалось записать пульс в %s", path, exc_info=True)
        await asyncio.sleep(every)


# ── Prometheus gauges/counters ────────────────────────────────────────────────
_g_open_positions = Gauge("bot_open_positions", "Открытых позиций")
_g_paper_balance = Gauge("bot_paper_balance_usdt", "Paper-баланс USDT")
_g_win_rate = Gauge("bot_win_rate", "Win rate по закрытым сделкам")
_g_total_pnl = Gauge("bot_total_pnl_usdt", "Суммарный реализованный PnL")
_g_consec_losses = Gauge("bot_consecutive_losses", "Убытков подряд (circuit breaker)")
_g_ai_calls = Gauge("bot_ai_calls_today", "AI-вызовов за сутки")
cycles_counter = Counter("bot_cycles_total", "Всего итераций торгового цикла")
# УЛУЧШЕНИЕ 8: метрики просадки для алерта HighDrawdown в Alertmanager
_g_peak_balance = Gauge("bitbot_peak_balance", "Исторический пик баланса USDT")
_g_balance = Gauge("bitbot_balance", "Текущий баланс USDT")

# WS-shadow: состояние публичных потоков
_g_ws_lag_p99 = Gauge(
    "bitbot_ws_lag_p99_ms",
    "p99 задержки WS-потока, мс (относительно лучшего)",
    ["stream"],
)
_g_ws_gaps = Gauge("bitbot_ws_gaps", "Пропуски (ресинки) WS-потока", ["stream"])
_g_ws_silence = Gauge(
    "bitbot_ws_seconds_since_last", "Секунд с последнего сообщения потока", ["stream"]
)
_g_ws_reconnects = Gauge("bitbot_ws_reconnects", "Переподключений WS")


def publish_ws_metrics(snapshot: Dict[str, Any]) -> None:
    """Выкладывает `StreamHealth.snapshot()` в Prometheus."""
    _g_ws_reconnects.set(snapshot.get("reconnects", 0))
    for name, m in (snapshot.get("streams") or {}).items():
        _g_ws_gaps.labels(name).set(m.get("gaps", 0))
        if m.get("seconds_since_last") is not None:
            _g_ws_silence.labels(name).set(m["seconds_since_last"])
        p99 = (m.get("lag_ms") or {}).get("p99")
        if p99 is not None:
            _g_ws_lag_p99.labels(name).set(p99)


_g_ws_rest_mismatch = Gauge(
    "bitbot_ws_rest_candle_mismatch",
    "Свечей, где WS и REST расходятся (или нет в WS)",
    ["symbol"],
)


def publish_candle_check(results: Dict[str, Dict[str, Any]]) -> None:
    """Результат `compare_with_rest` по символам → Prometheus (пропущенные проверки не публикуются)."""
    for sym, r in results.items():
        if "mismatched" in r:
            _g_ws_rest_mismatch.labels(sym).set(
                len(r["mismatched"]) + len(r.get("missing_in_ws", []))
            )


_bot: "TradingBot | None" = None
_server_task: "asyncio.Task[None] | None" = None
app = FastAPI(docs_url=None, redoc_url=None, title="BitbotBY health")


async def _snapshot() -> Dict[str, Any]:
    """
    Собирает метрики бота и обновляет Prometheus gauges.

    :return: Словарь с текущим состоянием бота для /health эндпоинта.
    """
    if _bot is None:
        return {}

    async with _bot._monitored_lock:
        positions = dict(_bot._monitored)

    consec = _bot._position_monitor._consecutive_losses
    _g_open_positions.set(len(positions))
    _g_paper_balance.set(_bot._paper_balance)
    _g_consec_losses.set(consec)
    _g_ai_calls.set(_bot.news._ai_calls_today)
    # УЛУЧШЕНИЕ 8: экспортируем баланс и пик для алерта HighDrawdown
    current_balance = _bot._paper_balance
    peak_balance = getattr(_bot._executor, "_peak_balance", current_balance)
    if peak_balance < current_balance:
        peak_balance = current_balance
    _g_balance.set(current_balance)
    _g_peak_balance.set(peak_balance)

    stats: Dict[str, Any] = {}
    try:
        stats = await _bot.trade_history.get_summary()
        _g_win_rate.set(stats.get("win_rate", 0.0))
        _g_total_pnl.set(stats.get("total_pnl", 0.0))
    except Exception:
        pass

    return {
        "is_running": _bot.is_running,
        "open_positions": len(positions),
        "symbols": list(positions.keys()),
        "consecutive_losses": consec,
        "paper_balance_usdt": round(_bot._paper_balance, 2),
        "current_regime": _bot._current_regime,
        "ai_scorer": getattr(_bot.news, "_ai_scorer", "unknown"),
        "ai_calls_today": _bot.news._ai_calls_today,
        "closed_trades": stats.get("closed_trades", 0),
        "win_rate": round(stats.get("win_rate", 0.0), 4),
        "total_pnl_usdt": round(stats.get("total_pnl", 0.0), 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/health")
async def health() -> JSONResponse:
    """Возвращает JSON-статус бота."""
    data = await _snapshot()
    status = "ok" if (data.get("is_running") is True) else "stopped"
    return JSONResponse({"status": status, **data})


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    """Возвращает метрики в формате Prometheus для scraping."""
    await _snapshot()
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def start_health_server(bot: "TradingBot", port: int = 8080) -> None:
    """
    Запускает HTTP сервер мониторинга как asyncio-задачу.

    Эндпоинты:
      GET /health  — JSON статус бота
      GET /metrics — Prometheus-формат для scraping

    :param bot: Экземпляр TradingBot (ссылка сохраняется в модуле).
    :param port: Порт (по умолчанию 8080).
    """
    global _bot, _server_task
    _bot = bot
    # Супервизор поднял нового бота в том же процессе: сервер уже слушает порт. Второй
    # на том же порту завершал весь процесс (uvicorn делает sys.exit).
    if _server_task is not None and not _server_task.done():
        return

    config = uvicorn.Config(
        app,
        # /health и /metrics показывают баланс и P&L: вне Docker — только локально.
        host=os.getenv("BIND_HOST", "127.0.0.1"),
        port=port,
        loop="none",
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    _server_task = asyncio.create_task(server.serve())

    def _on_server_done(task: asyncio.Task) -> None:
        if not task.cancelled() and task.exception():
            logger.error("Health server crashed: %s", task.exception())

    _server_task.add_done_callback(_on_server_done)
    logger.info("Health server started on :%d  (/health  /metrics)", port)
