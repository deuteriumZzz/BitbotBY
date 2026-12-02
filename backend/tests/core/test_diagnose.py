"""«Что с ботом» и журнал AI: причины видны, а случайность не выдаётся за ухудшение."""

import json
import os
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bitbot.ai.analyzer import AIAnalyzer
from bitbot.config.settings import Config
from bitbot.ops import diagnose as dg
from bitbot.storage import ai_log

NOW = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)


def rec(hours_ago, kind="signals", **kw):
    return {"ts": (NOW - timedelta(hours=hours_ago)).isoformat(), "kind": kind, **kw}


def every_15_min(start, end):
    return [rec(h / 4) for h in range(int(end * 4), int(start * 4) + 1)]


def trades(pnls, days_ago, **kw):
    at = (NOW - timedelta(days=days_ago)).isoformat()
    base = {"fees": 0.1, "strategy": "s", "reason": "sl", "closed": at}
    return [{**base, "pnl": p, **kw} for p in pnls]


def run(records=(), tr=(), calls=(), changes=(), days=7, **kw):
    return dg.diagnose(
        days, list(records), list(tr), list(calls), list(changes), now=NOW, **kw
    )


def titles(d, area):
    return [f["title"] for f in d["findings"] if f["area"] == area]


# ── почему молчал ─────────────────────────────────────────────────────────────


def test_silence_names_the_reason():
    work = every_15_min(24, 0)
    assert titles(run(work, days=1), "bot") == ["Бот работал без перерывов"]

    def gap(before, after):
        recs = every_15_min(24, 10) + before + after + every_15_min(4, 0)
        return run(recs, days=1)["timeline"][-1]["text"]

    stop = [rec(9.9, "lifecycle", event="stop", reason="app")]
    start = [rec(4.1, "run_config")]
    assert "из приложения" in gap(stop, start)
    assert "без предупреждения" in gap([], start)
    assert "не перезапускался" in gap([], [])
    quiet = run(every_15_min(24, 5), days=1)
    assert "до сих пор" in quiet["findings"][0]["text"] and quiet["uptime"] < 0.85


def test_crash_is_reported_with_its_error():
    crash = rec(2, "lifecycle", event="crash", reason="bybit timeout")
    d = run(every_15_min(24, 0) + [crash], days=1)
    assert "Падений: 1" in titles(d, "bot")
    assert any("bybit timeout" in x["text"] for x in d["timeline"])


# ── почему торгует хуже ───────────────────────────────────────────────────────


def test_worse_only_when_it_is_not_luck():
    good, bad = [1.0, 1.4, 0.8, 1.1] * 8, [-1.0, -0.6, -1.4, -0.9] * 8
    worse = run(tr=trades(bad, 2) + trades(good, 10))
    assert any("хуже" in t and "не случайность" in t for t in titles(worse, "trade"))
    noisy = [30.0, -31.0, 25.0, -27.0] * 8
    luck = run(tr=trades([x - 1 for x in noisy], 2) + trades(noisy, 10))
    assert "Хуже или лучше не стало" in titles(luck, "trade")
    assert "Сравнивать рано" in titles(run(tr=trades(bad, 2)[:5]), "trade")
    assert titles(run(), "trade") == ["Сделок не было"]


def test_where_the_money_went():
    tr = (
        trades([-5.0] * 10, 2, reason="sl")
        + trades([1.0] * 5, 2, reason="tp 2R")
        + trades([1.0] * 5, 2, reason="tp=3")
    )
    d = run(tr=tr)
    assert d["trade"]["by_exit"] == [
        {"name": "sl", "n": 10, "pnl": -50.0},
        {"name": "tp", "n": 10, "pnl": 10.0},
    ]
    text = next(
        f["text"] for f in d["findings"] if f["title"].startswith("Период в минусе")
    )
    assert "{exit:sl}" in text and "2.00" in text
    fees = run(tr=trades([-0.1] * 10, 2, fees=0.3))
    assert any("весь минус — это комиссии" in f["text"] for f in fees["findings"])


def test_setting_change_is_on_the_timeline():
    ch = {
        "ts": (NOW - timedelta(hours=3)).timestamp(),
        "changes": [{"label": "Плечо", "old": 3, "new": 10}],
    }
    old = {**ch, "ts": 0}
    line = run(changes=[ch, old])["timeline"]
    assert [x["text"] for x in line] == ["Плечо: 3 → 10"]


# ── AI ────────────────────────────────────────────────────────────────────────


def test_ai_lies_and_failures_are_counted():
    calls = [
        {"status": "ok", "tokens": {"total": 10}},
        {
            "status": "ok",
            "dropped": [{"why": ["unknown_symbol", "entry_off_snapshot"]}],
        },
        {"status": "bad_format"},
        {"status": "rate_limit"},
    ]
    d = run(calls=calls, ai_mode=True)
    assert d["ai"]["why"] == {"unknown_symbol": 1, "entry_off_snapshot": 1}
    assert "AI ошибается в ответах: 2 из 3" in titles(d, "ai")
    assert "AI не ответил 1 раз из 4" in titles(d, "ai")
    assert titles(run(ai_mode=True), "ai") == ["AI не отвечал"]
    assert titles(run(), "ai") == ["AI не участвовал"]


def analyzer(answers):
    ai = AIAnalyzer.__new__(AIAnalyzer)
    ai._runtime_config = None
    ai.logger = MagicMock()
    ai._provider_retry_after = {}
    ai._telegram = ai._emit = None
    ai._chain = lambda: [("groq", "m1"), ("gemini", "m2")]
    ai._build_prompt = lambda s, b: "ВОПРОС key=sk-abcdefghijklmnop"
    ai._call = AsyncMock(side_effect=answers)
    return ai


async def test_every_call_is_logged_with_question_answer_and_lies(monkeypatch):
    monkeypatch.setattr(Config, "AI_STRICT_VALIDATION", True)
    monkeypatch.setattr(Config, "AI_FORECAST_PROMPT", False)
    said = [
        {
            "symbol": "BTC/USDT",
            "action": "buy",
            "strategy": "s",
            "confidence": 0.9,
            "entry": 100.0,
            "stop_loss": 95.0,
            "take_profit": 110.0,
        },
        {"symbol": "ВЫДУМКА/USDT", "action": "buy", "strategy": "s", "confidence": 0.9},
        {
            "symbol": "BTC/USDT",
            "action": "buy",
            "strategy": "s",
            "confidence": 0.9,
            "entry": 777.0,
            "stop_loss": 700.0,
            "take_profit": 900.0,
        },
        {"symbol": "BTC/USDT", "action": "лететь", "strategy": "s", "confidence": 0.9},
    ]
    ai = analyzer(["это не json", json.dumps(said)])
    got = await ai.analyze([{"symbol": "BTC/USDT", "price": 100.0}], 1000.0)
    assert len(got) == 1

    ok, broken = ai_log.read()
    assert (broken["status"], broken["provider"]) == ("bad_format", "groq")
    assert (ok["status"], ok["provider"]) == ("ok", "gemini")
    why = {w for d in ok["dropped"] for w in d["why"]}
    assert {"unknown_symbol", "entry_off_snapshot", "bad_action"} <= why
    assert "prompt" not in ok  # список лёгкий

    full = ai_log.get(broken["id"])
    assert full["answer"] == "это не json" and full["prompt"].startswith("ВОПРОС")


async def test_provider_error_text_is_kept():
    ai = analyzer([RuntimeError("503 overloaded"), RuntimeError("503 overloaded")])
    ai._mark = MagicMock()
    ai._notify_provider_failure = ai._notify_all_exhausted = AsyncMock()
    assert await ai.analyze([{"symbol": "BTC/USDT", "price": 100.0}], 1000.0) == []
    assert [r["error"] for r in ai_log.read()] == ["503 overloaded"] * 2


def test_log_masks_secrets_forgets_old_days_and_refuses_paths():
    os.makedirs(ai_log.DIR)
    for day in ("2020-01-01", datetime.now(timezone.utc).date().isoformat()):
        open(os.path.join(ai_log.DIR, f"{day}.jsonl"), "w").close()
    os.remove(os.path.join(ai_log.DIR, f"{day}.jsonl"))
    ai_log.write(status="ok", prompt="api_key=SUPERSECRET123", answer="x" * 99_999)
    assert os.listdir(ai_log.DIR) == [f"{day}.jsonl"]  # старый день удалён
    rec_ = ai_log.get(ai_log.read()[0]["id"])
    assert (
        "SUPERSECRET123" not in rec_["prompt"]
        and len(rec_["answer"]) == ai_log.TEXT_LIMIT
    )
    for bad in ("../secrets", "2026-12-02", "2026-12-02./../../x", ""):
        assert ai_log.get(bad) is None


# ── остановка ─────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("pause, cancelled", [(0.0, False), (9.0, True)])
async def test_duplicate_signal_does_not_cut_the_cycle(monkeypatch, pause, cancelled):
    """Docker шлёт SIGTERM дважды подряд: второй через доли секунды — тот же самый."""
    import asyncio

    # модуль при импорте открывает logs/trading.log работающего бота
    monkeypatch.setattr("bitbot.infra.logger.setup_logging", lambda **kw: None)
    from bitbot.workers import supervisor as sv

    loop = asyncio.get_running_loop()
    handlers, clock, events = {}, {"t": 100.0}, []
    fake_loop = SimpleNamespace(
        add_signal_handler=lambda sig, fn, *a: handlers.setdefault(sig, (fn, a)),
        call_later=lambda *a: None,
        time=lambda: clock["t"],
    )
    stop = asyncio.Event()

    class Bot:
        stop_requested, stop_reason = False, "signal"
        _runtime_config = SimpleNamespace(
            mark_stopped=lambda why: events.append(("mark", why))
        )
        initialize = stop_ = AsyncMock()

        async def trading_loop(self):
            fn, args = next(iter(handlers.values()))
            fn(*args)
            clock["t"] += pause
            fn(*args)
            await asyncio.sleep(0.01)
            events.append("цикл доделан")

        def request_stop(self):
            Bot.stop_requested = True
            stop.set()

        async def stop(self):
            events.append("stop")

        def _ledger_write(self, kind, **kw):
            events.append((kind, kw["event"], kw["reason"]))

    monkeypatch.setattr(sv, "TradingBot", Bot)
    monkeypatch.setattr(sv.asyncio, "get_running_loop", lambda: fake_loop)
    monkeypatch.setattr(sv, "heartbeat_loop", AsyncMock())
    monkeypatch.setattr(sv.Config, "HEALTH_PORT", 0)
    await loop.create_task(sv.main())
    assert ("цикл доделан" in events) is not cancelled
    assert ("lifecycle", "stop", "signal") in events
    # Остановлен по команде: следующий запуск подождёт кнопки.
    assert events[-2:] == ["stop", ("mark", "signal")]
