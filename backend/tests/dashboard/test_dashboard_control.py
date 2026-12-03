"""API для MiniApp / Desktop (backend/bitbot/api/routers/control.py) и метрики (data.py)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
from datetime import datetime, timedelta
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from bitbot.api import data
from bitbot.api.routers import control
from bitbot.config import keys
from bitbot.config import secrets as ss
from bitbot.storage import bot_bus
from tests.infra.test_bot_bus import FakeRedis


class StrRedis(FakeRedis):
    """FakeRedis как у дашборда: decode_responses=True + множества."""

    def smembers(self, key):
        return set(self.kv.get(key) or set())

    def sadd(self, key, *values):
        self.kv.setdefault(key, set()).update(values)

    def srem(self, key, *values):
        (self.kv.get(key) or set()).difference_update(values)


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("DASHBOARD_API_KEY", raising=False)


@pytest.fixture()
def client():
    from bitbot.api import app

    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def keyed(monkeypatch):
    monkeypatch.setenv("DASHBOARD_API_KEY", "secret")
    from bitbot.api import app

    return TestClient(app, raise_server_exceptions=False)


def _trade(pnl, day, fee=1.0, strategy="rsi_momentum"):
    return {
        "pnl": pnl,
        "commission": fee,
        "exit_time": f"{day}T12:00:00",
        "strategy": strategy,
    }


# ── метрики ───────────────────────────────────────────────────────────────────


def test_compute_metrics_basic():
    trades = [
        _trade(10, "2026-10-01"),
        _trade(-5, "2026-10-01"),
        _trade(20, "2026-10-02"),
        _trade(-5, "2026-10-03"),
    ]
    m = data.compute_metrics(trades, 1000)
    assert m["n"] == 4
    assert m["net"] == 20 and m["fees"] == 4 and m["realized"] == 24
    assert m["win_rate"] == 0.5
    assert m["profit_factor"] == 3.0
    assert m["avg_win"] == 15 and m["avg_loss"] == 5 and m["rr"] == 3.0
    assert m["max_drawdown_pct"] == pytest.approx(0.5, abs=0.01)
    assert m["sharpe"] is None  # меньше 50 сделок


def test_compute_metrics_empty():
    m = data.compute_metrics([], 1000)
    assert m["n"] == 0 and m["win_rate"] is None and m["profit_factor"] is None


def test_sharpe_appears_from_50_trades():
    start = datetime(2026, 9, 1)
    trades = [
        _trade(5 if i % 3 else -4, (start + timedelta(days=i % 20)).date().isoformat())
        for i in range(60)
    ]
    trades.sort(key=lambda t: t["exit_time"])
    assert data.compute_metrics(trades, 1000)["sharpe"] is not None


def test_daily_pnl_groups_by_day():
    rows = data.daily_pnl(
        [_trade(10, "2026-10-01"), _trade(-4, "2026-10-01"), _trade(3, "2026-10-02")]
    )
    assert rows == [
        {"date": "2026-10-01", "net": 6.0, "fees": 2.0, "trades": 2},
        {"date": "2026-10-02", "net": 3.0, "fees": 1.0, "trades": 1},
    ]


def test_get_closed_trades_reads_paper_db(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    conn = sqlite3.connect(tmp_path / "data" / "trades_paper.db")
    conn.execute(
        "CREATE TABLE trades (symbol TEXT, strategy TEXT, pnl REAL, commission REAL,"
        " exit_time TEXT, status TEXT)"
    )
    conn.executemany(
        "INSERT INTO trades VALUES (?,?,?,?,?,?)",
        [
            ("SOL/USDT", "breakout", 12.0, 1.0, "2026-10-10T10:00:00", "closed"),
            ("ETH/USDT", "breakout", None, 1.0, None, "open"),
        ],
    )
    conn.commit()
    conn.close()
    with patch.object(data, "paper_mode", return_value=True):
        rows = data.get_closed_trades()
    assert [r["symbol"] for r in rows] == ["SOL/USDT"]


async def test_journal_reads_trades_with_reasons(tmp_path, monkeypatch, client):
    from bitbot.storage.trade_history import TradeHistory

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    th = TradeHistory(db_path=str(tmp_path / "data" / "trades_paper.db"))
    tid = await th.record_open(
        "SOL/USDT", "breakout", "sell", 100.0, 1.0, 0.7, 0.1, reasoning="Пробой вниз"
    )
    await th.record_close(tid, exit_price=90.0, commission=0.1, reason="tp")
    await th.record_open("ETH/USDT", "breakout", "buy", 10.0, 1.0, 0.6, 0.0)
    with patch.object(data, "paper_mode", return_value=True):
        (row,) = data.get_journal()
        resp = client.get("/api/journal?period=all")
        bad = client.get("/api/journal?period=year")
    assert row["symbol"] == "SOL/USDT" and row["side"] == "short"
    assert (row["reason"], row["reasoning"]) == ("tp", "Пробой вниз")
    assert row["pnl"] == pytest.approx(9.8) and row["fees"] == pytest.approx(0.2)
    assert resp.status_code == 200 and resp.json()["trades"] == [row]
    assert bad.status_code == 400


def test_setup_sees_keys_from_env(client, monkeypatch):
    from bitbot.config import secrets as secrets_store

    monkeypatch.setattr(secrets_store, "enabled", lambda: False)
    monkeypatch.setattr(secrets_store, "get_value", lambda env: os.getenv(env))
    monkeypatch.setenv("BYBIT_API_KEY", "k" * 18)
    monkeypatch.setenv("BYBIT_API_SECRET", "s" * 36)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    resp = client.get("/api/setup")
    assert resp.json() == {"keys_in_app": False, "bybit": True, "telegram": False}


def test_unknown_job_is_404_and_status_needs_redis(client):
    assert client.post("/api/jobs/rm-rf", json={}).status_code == 404
    with patch.object(data, "get_redis", return_value=None):
        assert client.get("/api/jobs").status_code == 503


def test_portfolio_key_follows_mode():
    with patch.object(data, "paper_mode", return_value=True):
        assert data.portfolio_key() == "portfolio_state_paper"
    with patch.object(data, "paper_mode", return_value=False):
        assert data.portfolio_key() == "portfolio_state_live"


# ── чтение ────────────────────────────────────────────────────────────────────


def test_state_without_redis(client):
    with (
        patch.object(data, "get_redis", return_value=None),
        patch.object(data, "check_healthcheck", return_value=False),
    ):
        resp = client.get("/api/state")
    assert resp.status_code == 200
    body = resp.json()
    assert body["bot"]["alive"] is False and body["positions"] == []
    assert body["market"] == {"season": None, "fear_greed": None}


def test_state_exposes_season_and_fear_greed(client):
    r = FakeRedis()
    r.set("bot:fear_greed", json.dumps({"value": 38, "label": "Fear"}))
    r.set("bot:season_index", json.dumps({"signal": "altcoin", "altcoin_index": 80}))
    with (
        patch.object(data, "get_redis", return_value=r),
        patch.object(data, "check_healthcheck", return_value=True),
    ):
        body = client.get("/api/state").json()
    assert body["market"]["fear_greed"] == {"value": 38, "label": "Fear"}
    assert body["market"]["season"]["signal"] == "altcoin"


def test_state_day_ref_only_for_today(client):
    from datetime import datetime, timedelta

    today = datetime.utcnow().date()
    r = FakeRedis()
    r.set(
        "bot:risk:daily_ref:paper",
        json.dumps({"date": today.isoformat(), "balance": 1000.0}),
    )
    with (
        patch.object(data, "get_redis", return_value=r),
        patch.object(data, "paper_mode", return_value=True),
        patch.object(data, "check_healthcheck", return_value=True),
    ):
        assert client.get("/api/state").json()["day_ref"] == {
            "date": today.isoformat(),
            "balance": 1000.0,
        }
        r.set(
            "bot:risk:daily_ref:paper",
            json.dumps(
                {"date": (today - timedelta(days=1)).isoformat(), "balance": 1.0}
            ),
        )
        assert client.get("/api/state").json()["day_ref"] is None


def test_metrics_rejects_unknown_period(client):
    assert client.get("/api/metrics?period=year").status_code == 400


# ── команды ───────────────────────────────────────────────────────────────────


def test_commands_disabled_without_api_key(client):
    with (
        patch("bitbot.api.auth.telegram_auth_configured", return_value=False),
        patch.object(data, "get_redis", return_value=None),
    ):
        resp = client.post("/api/bot/panic", json={"request_id": "req-00000001"})
    assert resp.status_code == 403
    assert resp.json()["error"]["code"] == "control_disabled"


def test_commands_need_api_key_header(keyed):
    resp = keyed.post("/api/bot/pause", json={"request_id": "req-00000001"})
    assert resp.status_code == 401


def test_commands_need_request_id(keyed):
    resp = keyed.post("/api/bot/pause", json={}, headers={"X-API-Key": "secret"})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "request_id_required"


def test_command_is_queued(keyed, monkeypatch):
    r = StrRedis()
    monkeypatch.setattr(control, "COMMAND_WAIT_SEC", 0.2)
    with patch.object(data, "get_redis", return_value=r):
        resp = keyed.post(
            "/api/bot/pause",
            json={"request_id": "req-00000002"},
            headers={"X-API-Key": "secret", "X-Client": "miniapp"},
        )
    assert resp.status_code == 202
    queued = r.lists[keys.COMMANDS]
    assert len(queued) == 1 and '"source": "miniapp"' in queued[0]


def test_repeated_request_returns_stored_result(keyed):
    r = StrRedis()
    bot_bus.enqueue(r, "pause", {}, "req-00000003", "app")
    r.set("bot:cmdres:req-00000003", '{"ok": true, "paused": true}')
    with patch.object(data, "get_redis", return_value=r):
        resp = keyed.post(
            "/api/bot/pause",
            json={"request_id": "req-00000003"},
            headers={"X-API-Key": "secret"},
        )
    assert resp.status_code == 200
    assert resp.json()["result"] == {"ok": True, "paused": True}
    assert len(r.lists[keys.COMMANDS]) == 1  # повтор не поставлен в очередь


def test_account_mode_validates_body(keyed):
    resp = keyed.post(
        "/api/account/mode",
        json={"request_id": "req-00000004", "paper": "no"},
        headers={"X-API-Key": "secret"},
    )
    assert resp.status_code == 400


# ── WebSocket ─────────────────────────────────────────────────────────────────


def test_ws_rejects_wrong_token(keyed):
    with keyed.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": "nope"})
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_json()
    assert closed.value.code == 4401  # приложение по этому коду идёт на вход


def test_update_position_needs_fields(keyed):
    resp = keyed.patch(
        "/api/positions/7",
        json={"request_id": "req-00000020"},
        headers={"X-API-Key": "secret"},
    )
    assert resp.status_code == 400


def test_pending_signals_survive_reconnect(client):
    r = StrRedis()
    r.set("bot:pending_signal:sig7", '{"id": "sig7", "symbol": "SOL/USDT"}')
    with patch.object(data, "get_redis", return_value=r):
        resp = client.get("/api/signals/pending")
    assert resp.json() == [{"id": "sig7", "symbol": "SOL/USDT"}]


H = {"X-API-Key": "secret"}


def test_candles_live_from_bybit_sorted_oldest_first(client, monkeypatch):
    class _Resp:
        def json(self):
            return {
                "result": {
                    "list": [
                        ["1758593700000", "2", "3", "1", "2.5", "10", "25"],
                        ["1758592800000", "1", "2", "0.5", "1.5", "10", "15"],
                    ]
                }
            }

    class _Client:
        def __init__(self, **_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def get(self, url, params):
            assert params == {
                "category": "linear",
                "symbol": "SOLUSDT",
                "interval": "15",
                "limit": 200,
            }
            return _Resp()

    monkeypatch.setattr("httpx.AsyncClient", _Client)
    assert client.get("/api/candles?symbol=SOL/USDT&tf=15m").json() == [
        {"time": 1758592800, "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5},
        {"time": 1758593700, "open": 2.0, "high": 3.0, "low": 1.0, "close": 2.5},
    ]


def test_candles_from_cache(client, tmp_path, monkeypatch):
    # Без связи с биржей — файл истории DataLoader.
    async def _offline(*_):
        return []

    monkeypatch.setattr(control, "_bybit_candles", _offline)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data" / "cache").mkdir(parents=True)
    (tmp_path / "data" / "cache" / "SOL_USDT_15m.csv").write_text(
        ",timestamp,open,high,low,close,volume\n"
        "0,1758592800000,216.61,217.86,216.35,217.45,12739.0\n"
    )
    resp = client.get("/api/candles?symbol=SOL/USDT&tf=15m")
    assert resp.json() == [
        {
            "time": 1758592800,
            "open": 216.61,
            "high": 217.86,
            "low": 216.35,
            "close": 217.45,
        }
    ]
    assert client.get("/api/candles?symbol=../etc&tf=15m").status_code == 400


def test_all_strategies_are_switched_at_once(keyed):
    from bitbot.domain.strategies import STRATEGY_REGISTRY

    r, names = StrRedis(), list(STRATEGY_REGISTRY)

    def enabled():
        rows = keyed.get("/api/strategies", headers=H).json()
        return {s["name"] for s in rows if s["enabled"]}

    def switch(body):
        return keyed.post("/api/strategies/bulk", json=body, headers=H).status_code

    with patch.object(data, "get_redis", return_value=r):
        assert switch({"names": names, "enabled": False}) == 200 and not enabled()
        assert switch({"names": names[:3], "enabled": True}) == 200
        assert enabled() == set(names[:3])
        # ошибка в списке не меняет ничего
        assert switch({"names": [names[5], "нет такой"], "enabled": True}) == 404
        assert enabled() == set(names[:3])
        assert switch({"names": "ema_crossover", "enabled": True}) == 400
        assert switch({"names": names, "enabled": "да"}) == 400


def test_every_strategy_is_described_in_the_app():
    from pathlib import Path

    from bitbot.domain.strategies import STRATEGY_REGISTRY

    root = Path(__file__).resolve().parents[3]
    text = (root / "frontend/src/features/strategyInfo.ts").read_text(encoding="utf-8")
    described = set(re.findall(r"^  ([a-z0-9_]+): \[", text, flags=re.M))
    assert described == set(STRATEGY_REGISTRY)


def test_coin_rules_are_saved_per_profile_and_reset(keyed):
    r = StrRedis()
    with patch.object(data, "get_redis", return_value=r):
        body = {"profile": "bluechip", "pick": {"n": 15, "max_range": 12}}
        got = keyed.put("/api/coins", json=body, headers=H).json()
        assert got["bluechip"]["pick"]["max_range"] == 12
        assert got["altcoin"]["pick"] == got["altcoin"]["default"]
        assert keyed.get("/api/coins", headers=H).json() == got
        body["pick"] = {"min_range": 20}  # «от» больше сохранённого «до»
        bad = keyed.put("/api/coins", json=body, headers=H)
        assert bad.status_code == 422 and "меньше" in bad.json()["error"]["message"]
        for wrong in ({"profile": "x", "pick": {}}, {"profile": "meme", "pick": 5}):
            assert keyed.put("/api/coins", json=wrong, headers=H).status_code == 400
        back = {"profile": "bluechip", "pick": None}
        got = keyed.put("/api/coins", json=back, headers=H).json()
        assert got["bluechip"]["pick"] == got["bluechip"]["default"]


def test_symbols_normalised_and_conflicts_rejected(keyed):
    r = StrRedis()
    with patch.object(data, "get_redis", return_value=r):
        ok = keyed.put(
            "/api/symbols",
            json={"forced": ["sol", "LINK/USDT"], "excluded": ["hype"]},
            headers=H,
        )
        assert ok.json() == {
            "forced": ["LINK/USDT", "SOL/USDT"],
            "excluded": ["HYPE/USDT"],
        }
        got = keyed.get("/api/symbols", headers=H).json()
        assert got["excluded"] == ["HYPE/USDT"]
        # Стейблкоины исключены всегда — список отдаётся, чтобы приложение их показало.
        assert "USDC" in got["builtin"] and "DAI" in got["builtin"]
        bad = keyed.put(
            "/api/symbols", json={"forced": ["SOL"], "excluded": ["SOL"]}, headers=H
        )
        assert bad.status_code == 400


def test_alert_cooldown_validated(keyed):
    with patch.object(data, "get_redis", return_value=StrRedis()):
        bad = keyed.patch(
            "/api/alerts/drawdown", json={"cooldown_min": 5000}, headers=H
        )
        assert bad.status_code == 400
        unknown = keyed.patch("/api/alerts/nope", json={"enabled": False}, headers=H)
        assert unknown.status_code == 404


def test_profile_and_strategy_validation(keyed):
    with patch.object(data, "get_redis", return_value=StrRedis()):
        assert (
            keyed.post("/api/profile", json={"name": "moon"}, headers=H).status_code
            == 400
        )
        resp = keyed.patch("/api/strategies/nope", json={"enabled": False}, headers=H)
        assert resp.status_code == 404


# ── AI-провайдеры ─────────────────────────────────────────────────────────────

_KEY = "k" * 20


def _keys(*envs):
    """Ключи «сохранены» только для перечисленных переменных."""
    return patch.object(
        control.secrets_store,
        "get_value",
        side_effect=lambda env: _KEY if env in envs else None,
    )


def test_ai_view_free_chain_by_default(client):
    with (
        patch.object(data, "get_redis", return_value=StrRedis()),
        _keys("GROQ_API_KEY", "DEEPSEEK_API_KEY"),
    ):
        body = client.get("/api/ai").json()
    assert [c["provider"] for c in body["chain"]] == [
        "groq",
        "deepseek",
    ]  # платный — после
    groq = next(p for p in body["providers"] if p["id"] == "groq")
    assert groq["key_set"] and groq["usable"] and groq["free"]
    assert len(body["providers"]) == 5
    assert _KEY not in json.dumps(body)  # значения ключей не отдаются


def test_put_ai_chain_applies_and_validates(keyed):
    r = StrRedis()
    h = {"X-API-Key": "secret"}
    with (
        patch.object(data, "get_redis", return_value=r),
        _keys("GROQ_API_KEY", "DEEPSEEK_API_KEY"),
    ):
        bad = keyed.put("/api/ai/chain", json={"models": {"nope": "m"}}, headers=h)
        ok = keyed.put(
            "/api/ai/chain",
            json={"models": {"groq": "openai/gpt-oss-20b"}},
            headers=h,
        )
    assert bad.status_code == 400
    assert ok.status_code == 200
    chain = ok.json()["chain"]
    assert [c["provider"] for c in chain] == ["groq", "deepseek"]
    assert chain[0]["model"] == "openai/gpt-oss-20b"
    assert json.loads(r.get("bot:ai_chain"))["models"] == {"groq": "openai/gpt-oss-20b"}
    assert r.published[-1][0] == keys.EVENTS
    assert r.published[-1][1]["data"] == {"keys": ["AI_CHAIN"]}


def test_put_ai_chain_needs_login(client):
    with patch.object(data, "get_redis", return_value=StrRedis()):
        resp = client.put("/api/ai/chain", json={"models": {}})
    assert resp.status_code in (401, 403)


def test_reset_config_route(keyed):
    r = FakeRedis()
    with patch.object(data, "get_redis", return_value=r):
        resp = keyed.post("/api/config/reset", headers={"X-API-Key": "secret"})
    assert resp.status_code == 200
    assert set(resp.json()) == {"applied_hot", "pending_restart"}
    assert "config.changed" in [m["type"] for _, m in r.published]


def test_strategies_rows_carry_type_and_markets(client):
    with patch.object(data, "get_redis", return_value=StrRedis()):
        rows = client.get("/api/strategies").json()
    assert rows and all(
        r["type"] in ("trending", "ranging", "volatile", "any") for r in rows
    )
    assert {r["markets"] for r in rows} <= {"spot", "futures", "both"}


# ── качество исполнения ───────────────────────────────────────────────────────


def _ex(action, signal, fill, lat_s=0.2):
    return {
        "action": action,
        "signal_price": signal,
        "fill_price": fill,
        "order_sent_at": 100.0,
        "order_filled_at": 100.0 + lat_s,
    }


def test_execution_hides_averages_on_small_sample():
    m = data.compute_execution([_ex("buy", 100, 101)] * (data.EXEC_MIN_TRADES - 1))
    assert m["n"] == data.EXEC_MIN_TRADES - 1
    assert m["latency_ms_avg"] is None and m["slippage_pct_avg"] is None


def test_execution_slippage_is_signed_against_direction():
    # buy дороже сигнала (+1%) и sell дешевле сигнала (+1%) — оба хуже для сделки;
    # buy дешевле сигнала даёт улучшение (минус).
    rows = [_ex("buy", 100, 101), _ex("sell", 100, 99)] * 10 + [_ex("buy", 100, 99)] * 0
    m = data.compute_execution(rows)
    assert m["slippage_pct_avg"] == pytest.approx(1.0)
    assert m["latency_ms_avg"] == pytest.approx(200.0)
    better = data.compute_execution([_ex("sell", 100, 101)] * data.EXEC_MIN_TRADES)
    assert better["slippage_pct_avg"] == pytest.approx(-1.0)
    assert better["slippage_pct_worst"] == pytest.approx(-1.0)


async def test_execution_endpoint_skips_old_null_rows(tmp_path, monkeypatch, client):
    from bitbot.storage.trade_history import TradeHistory

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    th = TradeHistory(db_path=str(tmp_path / "data" / "trades_paper.db"))
    await th.record_open("A/USDT", "s", "buy", 1.0, 1.0, 0.5)  # старая строка, NULL
    for _ in range(data.EXEC_MIN_TRADES):
        await th.record_open(
            "A/USDT", "s", "buy", 101.0, 1.0, 0.5,
            signal_price=100.0, fill_price=101.0, order_sent_at=5.0, order_filled_at=5.1,
        )  # fmt: skip
    with patch.object(data, "paper_mode", return_value=True):
        body = client.get("/api/metrics/execution?period=all").json()
        bad = client.get("/api/metrics/execution?period=year")
    assert body["n"] == data.EXEC_MIN_TRADES and body["simulated"] is True
    assert body["slippage_pct_avg"] == pytest.approx(1.0)
    assert bad.status_code == 400


def _telegram_transport(status, payload):
    def handler(request):
        assert "/getUpdates" in request.url.path
        return httpx.Response(status, json=payload)

    return httpx.MockTransport(handler)


def test_find_telegram_chat_returns_private_chats(client, monkeypatch):
    real = httpx.AsyncClient
    transport = _telegram_transport(
        200,
        {
            "ok": True,
            "result": [
                {"message": {"chat": {"id": 5, "type": "private", "first_name": "Я"}}}
            ],
        },
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real(transport=transport, timeout=kw.get("timeout")),
    )
    with patch.object(control, "_control_denied", return_value=None):
        resp = client.post("/api/secrets/telegram/chat", json={"token": "1" * 40})
    assert resp.status_code == 200 and resp.json() == {
        "chats": [{"id": "5", "name": "Я"}]
    }


@pytest.mark.parametrize("status,code", [(401, "bad_token"), (409, "busy")])
def test_find_telegram_chat_explains_failures(client, monkeypatch, status, code):
    real = httpx.AsyncClient
    transport = _telegram_transport(status, {"ok": False})
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: real(transport=transport, timeout=kw.get("timeout")),
    )
    with patch.object(control, "_control_denied", return_value=None):
        resp = client.post("/api/secrets/telegram/chat", json={"token": "1" * 40})
    assert resp.json()["error"]["code"] == code


def test_find_telegram_chat_needs_token_and_control(client):
    with (
        patch.object(control, "_control_denied", return_value=None),
        patch.object(ss, "get_value", return_value=None),
    ):
        assert (
            client.post("/api/secrets/telegram/chat", json={}).json()["error"]["code"]
            == "no_token"
        )
    assert client.post(
        "/api/secrets/telegram/chat", json={"token": "x"}
    ).status_code in (401, 403)


def test_launcher_toggle_request_is_whitelisted(keyed, monkeypatch, tmp_path):
    monkeypatch.setattr(control, "_LAUNCHER_DIR", tmp_path)
    h = {"X-API-Key": "secret"}
    with patch.object(data, "get_redis", return_value=FakeRedis()):
        off = keyed.post(
            "/api/launcher", json={"setting": "autostart", "on": True}, headers=h
        )
        assert off.status_code == 404  # не лаунчер — переключать нечего

        monkeypatch.setenv("BITBOT_LOCAL_MODE", "1")
        ok = keyed.post(
            "/api/launcher", json={"setting": "autostart", "on": True}, headers=h
        )
        req = json.loads((tmp_path / "launcher_request.json").read_text())
        assert req["id"] == ok.json()["id"] and req["setting"] == "autostart"

        for bad in ({"setting": "phone", "on": True}, {"setting": "x", "on": True}):
            assert keyed.post("/api/launcher", json=bad, headers=h).status_code == 400
        phone_off = {"setting": "phone", "on": False}
        assert keyed.post("/api/launcher", json=phone_off, headers=h).is_success

        (tmp_path / "launcher.json").write_text(json.dumps({"helper": True, "at": 0}))
        assert (
            keyed.get("/api/launcher", headers=h).json()["helper"] is False
        )  # устарело


def test_risk_presets_api_is_the_telegram_source(client):
    from bitbot.config.runtime import RISK_PRESETS

    with patch.object(data, "get_redis", return_value=FakeRedis()):
        got = client.get("/api/risk/presets").json()
    assert got == RISK_PRESETS
    assert set(got["moderate"]) == {
        "MAX_POSITIONS",
        "RISK_PER_TRADE",
        "DRAWDOWN_SCALE_ENABLED",
        "LEVERAGE_MODE",
    }


def test_sharpe_counts_days_without_trades():
    # Те же сделки, но разнесённые на редкие дни: пустые дни (доходность 0) снижают Sharpe.
    start = datetime(2026, 9, 1)
    pnls = [5 if i % 3 else -4 for i in range(60)]
    dense = [
        _trade(p, (start + timedelta(days=i % 20)).date().isoformat())
        for i, p in enumerate(pnls)
    ]
    sparse = [
        _trade(p, (start + timedelta(days=(i % 20) * 5)).date().isoformat())
        for i, p in enumerate(pnls)
    ]
    for ts in (dense, sparse):
        ts.sort(key=lambda t: t["exit_time"])
    d, s = data.compute_metrics(dense, 1000), data.compute_metrics(sparse, 1000)
    assert d["sharpe_days"] == 20 and s["sharpe_days"] == 96
    assert s["sharpe"] < d["sharpe"]
