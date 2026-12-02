"""После перезапуска счёт Paper сходится с базой сделок, закрытые сделки не воскресают."""

from unittest.mock import AsyncMock, patch

import pytest

from bitbot.storage.trade_history import TradeHistory
from tests.core.test_reconciliation import _cfg_defaults, make_bot


@pytest.fixture
async def history(tmp_path):
    h = TradeHistory(str(tmp_path / "t.db"))
    yield h
    h._conn.close()


async def _trade(h, sym, side="buy", entry=100.0, qty=2.0):
    return await h.record_open(sym, "s", side, entry, qty, 0.8, commission=0.2)


async def _restart(history, monitored, balance):
    bot = make_bot(paper=True)
    bot.trade_history = history
    bot.portfolio_manager._save_portfolio_state = AsyncMock()
    bot.portfolio_manager.current_balance = balance
    bot._monitored.clear()
    bot._monitored.update(monitored)
    with patch("bitbot.workers.bot.Config") as cfg:
        _cfg_defaults(cfg)
        cfg.PAPER_TRADING, cfg.INITIAL_BALANCE = True, 10_000.0
        await bot._reconcile_paper_positions()
    return bot


def _pos(trade_id, qty=2.0, lev=2):
    return {"trade_id": trade_id, "side": "buy", "qty": qty, "entry": 100.0, "lev": lev}


async def test_closed_trade_does_not_come_back(history):
    dead, alive = await _trade(history, "A/USDT"), await _trade(history, "B/USDT")
    await history.record_close(dead, 110.0, commission=0.2, reason="tp")
    bot = await _restart(history, {"A/USDT": _pos(dead), "B/USDT": _pos(alive)}, 5_000)
    assert set(bot._monitored) == {"B/USDT"}
    # +20 − 0.4 комиссий по A; у B списаны залог 200/2 и комиссия за вход 0.2
    assert bot.portfolio_manager.current_balance == pytest.approx(10_000 + 19.6 - 100.2)


async def test_partial_close_is_counted_once(history):
    t = await _trade(history, "A/USDT")
    await history.record_partial_close(t, 1.0, 110.0, commission=0.11)
    bot = await _restart(history, {"A/USDT": _pos(t, qty=1.0)}, 1.0)
    # +10 за половину, комиссии 0.2 + 0.11, залог остатка 100/2
    assert bot.portfolio_manager.current_balance == pytest.approx(10_000 + 9.69 - 50)


async def test_last_trade_closed_before_restart(history):
    t = await _trade(history, "A/USDT")
    await history.record_close(t, 95.0, commission=0.2, reason="sl")
    bot = await _restart(history, {"A/USDT": _pos(t)}, 9_000)
    assert not bot._monitored
    assert bot.portfolio_manager.current_balance == pytest.approx(10_000 - 10.4)
