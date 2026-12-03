"""Три переключателя меняют сделку: настоящая вероятность, стресс-лимит, доля счёта в Live."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from bitbot.ai.reliability.calibration import IsotonicCalibrator
from bitbot.config.runtime import RuntimeConfig
from bitbot.config.settings import Config
from bitbot.execution.order_executor import OrderExecutor
from bitbot.research import meta_dataset, meta_gate
from bitbot.risk.stress import portfolio_stress
from tests.core.test_order_executor_extra import (
    _BT_STATS,
    _TOP_BUY,
    _make_cfg,
    _make_executor,
)
from tests.infra.test_bot_bus import FakeRedis


@pytest.fixture
def rc():
    return RuntimeConfig(MagicMock(redis_client=FakeRedis()))


@pytest.fixture
def ex(rc):
    e = OrderExecutor.__new__(OrderExecutor)
    e._runtime_config, e.meta_gate, e.last_meta = rc, None, {}
    e._corr_filter = MagicMock(returns=lambda s: None)
    e._get_monitored = lambda: {}
    return e


# ── доля счёта в Live ─────────────────────────────────────────────────────────


def test_live_share_is_hot_and_never_touches_paper(ex, rc):
    rc.set_hot("LIVE_CAPITAL_SHARE", 0.05)
    with patch.object(Config, "PAPER_TRADING", True):
        assert ex._capital_share() == 1.0
    with patch.object(Config, "PAPER_TRADING", False):
        assert ex._capital_share() == 0.05
        rc.set_hot("LIVE_CAPITAL_SHARE", 0.5)
        assert ex._capital_share() == 0.5


# ── стресс ────────────────────────────────────────────────────────────────────


def _pos(side, usd):
    return {"side": side, "qty": usd, "entry": 1.0, "lev": 1}


def test_stress_counts_both_directions():
    longs = portfolio_stress({"A": _pos("buy", 1000)}, 10_000, lambda s: None)
    assert longs["down"] == -200 and longs["up"] == 200 and longs["loss_pct"] == 0.02
    shorts = portfolio_stress({"A": _pos("sell", 1000)}, 10_000, lambda s: None)
    assert shorts["down"] == 200 and shorts["loss_pct"] == 0.02  # теряет на росте
    both = {"A": _pos("buy", 1000), "B": _pos("sell", 1000)}
    assert portfolio_stress(both, 10_000, lambda s: None)["loss_pct"] == 0.0


def test_new_trade_is_judged_with_the_open_ones(ex):
    ex._get_monitored = lambda: {"A": _pos("buy", 4000), "NEW": None}
    now, after = ex._stress_after("NEW", "buy", 1000, 1.0, 6000)
    assert (now, after) == (0.08, 0.1)
    now, hedge = ex._stress_after("NEW", "sell", 1000, 1.0, 6000)
    assert hedge < now  # хедж уменьшает убыток — такую сделку лимит не держит


# ── настоящая вероятность ─────────────────────────────────────────────────────


def _rows(n, informative, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        conf = float(rng.choice([0.6, 0.9]))
        p = (0.75 if conf > 0.8 else 0.15) if informative else 0.3
        win = bool(rng.random() < p)
        out.append(
            {
                "confidence": conf,
                "side": "buy",
                "regime": "trending_up",
                "strategy": "s",
                "pnl": 1.0 if win else -1.0,
                "win": win,
            }
        )
    return out


def test_gate_learns_which_signals_pay_off():
    gate = meta_gate.MetaGate(_rows(900, informative=True))
    assert gate.usable and 0.45 < gate.need < 0.55
    rec = {"action": "buy", "_regime": "trending_up", "strategy": "s"}
    good = gate.check({**rec, "confidence": 0.9})
    bad = gate.check({**rec, "confidence": 0.6})
    assert good["allow"] and not bad["allow"] and good["p"] > 0.6 > 0.3 > bad["p"]


def test_calibrator_gives_one_answer_for_equal_confidence():
    p = np.array([0.6] * 50 + [0.85] * 50)
    y = np.array([0, 1] * 25 + [1] * 10 + [0] * 40, float)  # порядок исходов любой
    cal = IsotonicCalibrator().fit(p, np.r_[y[:50][::-1], y[50:]])
    same = IsotonicCalibrator().fit(p, y)
    assert cal.predict([0.6, 0.85]).tolist() == same.predict([0.6, 0.85]).tolist()
    up = IsotonicCalibrator().fit(p, np.r_[y[50:], y[:50]])
    assert up.predict([0.6, 0.85]).round(2).tolist() == [0.2, 0.5]


def test_useless_confidence_never_gets_the_vote():
    usable = [meta_gate.MetaGate(_rows(600, False, s)).usable for s in range(6)]
    assert sum(usable) <= 1  # шум проходит проверку не чаще случайного


def test_gate_waits_for_enough_trades_and_is_silent_until_ready(ex, tmp_path):
    log = tmp_path / "l.jsonl"
    log.write_text(json.dumps({"kind": "outcome", "decision_id": "x"}) + "\n")
    assert meta_gate.fit(str(log)) is None
    assert ex._meta_verdict("A", {"confidence": 0.9}) is None
    ex.meta_gate = MagicMock(usable=False)
    assert ex._meta_verdict("A", {}) is None
    ex.meta_gate = MagicMock(usable=True)
    ex.meta_gate.check.side_effect = RuntimeError
    assert ex._meta_verdict("A", {}) is None  # сбой модели вход не ломает


def test_app_sees_promises_against_results():
    s = meta_gate.summary(_rows(80, informative=False))
    assert not s["ready"] and s["honest"] is False
    assert {b["promised"] for b in s["bins"]} == {0.6, 0.9}
    assert sum(b["n"] for b in s["bins"]) == 80
    assert meta_gate.summary([])["bins"] == [] and meta_dataset.NEED == 500


# ── сделка целиком: переключатель → открылась или нет и на сколько ────────────


async def _open(rc, *, paper=True, gate=None, held=None, conflict=None):
    ex, monitored, _ = _make_executor(dict(held or {}), rc)
    ex.meta_gate, ex.entry_conflict = gate, conflict
    ex._corr_filter.returns = lambda s: None
    ex._risk_manager.calculate_kelly_size = MagicMock(return_value=1e9)  # не мешает
    rc.set_auto_execute(True)
    rc.set_max_positions(10)
    cfg = _make_cfg(paper=paper)
    with (
        patch("bitbot.execution.order_executor.Config", cfg),
        patch(
            "bitbot.storage.trade_history.get_backtest_stats", return_value=_BT_STATS
        ),
    ):
        await ex.execute(dict(_TOP_BUY), {}, 10_000.0)
    pos = monitored.get("BTC/USDT")
    return (pos["qty"] * 100 if pos else 0.0), ex.last_reject.get("BTC/USDT", "")


async def test_stress_limit_stops_the_trade_that_makes_a_crash_worse(rc):
    held = {"ETH/USDT": {"side": "buy", "qty": 30.0, "entry": 100.0, "lev": 1}}
    assert (await _open(rc, held=held))[0] == pytest.approx(100, rel=0.02)  # выключен
    rc.set_hot("STRESS_LIMIT", 0.02)
    size, why = await _open(rc, held=held)
    assert size == 0 and "обвале" in why
    rc.set_hot("STRESS_LIMIT", 0.5)
    assert (await _open(rc, held=held))[0] > 0


async def test_gate_switch_decides_only_when_it_is_on_and_ready(rc):
    bad = MagicMock(usable=True)
    bad.check.return_value = {"p": 0.31, "need": 0.4, "allow": False}
    assert (await _open(rc, gate=bad))[0] > 0  # выключен: только наблюдает
    rc.set_hot("META_GATE", True)
    size, why = await _open(rc, gate=bad)
    assert size == 0 and "31%" in why and "40%" in why
    bad.usable = False
    assert (await _open(rc, gate=bad))[0] > 0  # не прошла проверку — не голосует


async def test_live_share_scales_the_real_order(rc):
    full, why = await _open(rc, paper=False)
    assert full == pytest.approx(100, rel=0.02), why
    rc.set_hot("LIVE_CAPITAL_SHARE", 0.25)
    part, _ = await _open(rc, paper=False)
    assert part == pytest.approx(25, rel=0.02)
    assert (await _open(rc, paper=True))[0] == pytest.approx(100, rel=0.02)


async def test_trade_doomed_by_exit_rule_is_not_opened(rc):
    assert (await _open(rc, conflict=lambda sym, side: ""))[0] > 0
    size, why = await _open(rc, conflict=lambda sym, side: "крайняя жадность")
    assert size == 0 and why == "крайняя жадность"


# ── «Защита и наблюдение»: выключатели на ходу ────────────────────────────────


@pytest.fixture
def guard_bot(monkeypatch):
    from bitbot.config.flags import SWITCHES
    from bitbot.config.runtime import RuntimeConfig
    from bitbot.workers import ops
    from tests.dashboard.test_dashboard_control import StrRedis

    for key in SWITCHES:  # monkeypatch вернёт прежние значения после теста
        monkeypatch.setattr(Config, key, key != "AI_RAG_CONTEXT")
    monkeypatch.setattr(Config, "PAPER_TRADING", True)
    started = []

    def forever(name):
        async def loop(bot):
            started.append(name)
            await asyncio.Event().wait()

        return loop

    for name in ("ws_shadow_loop", "db_backup_loop", "rag_refresh_loop"):
        monkeypatch.setattr(ops, name, forever(name))
    bot = SimpleNamespace(
        _runtime_config=RuntimeConfig(MagicMock(redis_client=StrRedis())),
        _ws_task=None,
        _backup_task=None,
        _rag_task=None,
        ws_stream="поток",
        rag="индекс",
        publish_ops_status=MagicMock(),
    )
    defaults = {k: getattr(Config, k) for k in SWITCHES}
    return bot, defaults, started


async def test_every_guard_switch_takes_effect_without_restart(guard_bot):
    from bitbot.config.flags import SWITCHES
    from bitbot.workers import ops

    bot, defaults, _ = guard_bot
    assert ops.apply_switches(bot, defaults) == []
    for key in SWITCHES:
        for value in (not defaults[key], defaults[key]):
            bot._runtime_config.set_hot(key, value)
            assert ops.apply_switches(bot, defaults) == [key]
            assert getattr(Config, key) is value


async def test_risk_thresholds_take_effect_without_restart(guard_bot, monkeypatch):
    """Порог, изменённый в приложении, бот берёт за пару секунд; сброс возвращает прежний."""
    import os

    from bitbot.config import registry as reg
    from bitbot.market.correlation_filter import CorrelationFilter
    from bitbot.workers import ops

    bot, switches, _ = guard_bot
    factory = {k: getattr(Config, k) for k in reg.LIVE_KEYS}
    for k in reg.LIVE_KEYS:  # вернуть после теста и Config, и окружение
        monkeypatch.setattr(Config, k, factory[k])
        monkeypatch.setenv(k, str(factory[k]))
    bot.corr_filter = CorrelationFilter(window=50, max_corr=0.85)
    defaults = {**switches, **factory}
    assert ops.apply_switches(bot, defaults) == []
    for k in reg.LIVE_KEYS:
        s = reg.BY_KEY[k]
        new = not factory[k] if s.type == "bool" else s.min
        bot._runtime_config.set_hot(k, new)
        assert ops.apply_switches(bot, defaults) == ([k] if new != factory[k] else [])
        assert getattr(Config, k) == new, k
    assert bot.corr_filter._window == Config.CORRELATION_WINDOW == 10
    assert bot._silent_death_hours == Config.SILENT_DEATH_HOURS
    assert os.environ["LEVERAGE_MAX"] == "1"  # его увидят обучение и бэктест

    bot._runtime_config.set_hot("DAILY_LOSS_LIMIT", 99)  # битая запись
    ops.apply_switches(bot, defaults)
    assert Config.DAILY_LOSS_LIMIT == factory["DAILY_LOSS_LIMIT"]

    bot._runtime_config.reset_to_defaults([])
    ops.apply_switches(bot, defaults)
    assert {k: getattr(Config, k) for k in reg.LIVE_KEYS} == factory


async def test_switch_starts_and_stops_its_background_work(guard_bot):
    from bitbot.workers import ops

    bot, defaults, started = guard_bot
    ops.apply_switches(bot, defaults)
    await asyncio.sleep(0)
    assert sorted(started) == ["db_backup_loop", "ws_shadow_loop"] and not bot._rag_task
    ws = bot._ws_task
    bot._runtime_config.set_hot("WS_SHADOW_ENABLED", False)
    bot._runtime_config.set_hot("AI_RAG_CONTEXT", True)
    ops.apply_switches(bot, defaults)
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert ws.cancelled() and bot._ws_task is None and bot.ws_stream is None
    assert "rag_refresh_loop" in started
    first = bot._rag_task
    ops.apply_switches(bot, defaults)
    assert bot._rag_task is first  # работающее второй раз не запускается
    bot._runtime_config.set_hot("AI_RAG_CONTEXT", False)
    ops.apply_switches(bot, defaults)
    assert (
        bot._rag_task is None and bot.rag is None
    )  # старая память в запрос не попадёт


async def test_funding_does_not_turn_itself_on_in_live(guard_bot, monkeypatch):
    from bitbot.workers import ops

    bot, defaults, _ = guard_bot
    monkeypatch.setattr(Config, "PAPER_TRADING", False)
    assert ops.apply_switches(bot, defaults) == ["FUNDING_IN_PNL"]
    assert Config.FUNDING_IN_PNL is False


async def test_loop_reports_a_change_once(guard_bot, monkeypatch):
    from bitbot.workers import ops

    bot, defaults, _ = guard_bot
    record = MagicMock()
    monkeypatch.setattr(ops, "run_config_record", record)
    bot._runtime_config.set_hot("RISK_GATE_SHADOW", False)
    naps = []

    async def sleep(_):
        naps.append(1)
        if len(naps) > 9:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await ops.switches_loop(bot, defaults, sleep=sleep)
    record.assert_called_once_with(bot, event="switch", changed=["RISK_GATE_SHADOW"])
    assert bot.publish_ops_status.call_count == 4  # сразу и пока поднимается соединение
