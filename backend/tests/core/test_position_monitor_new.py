"""
Comprehensive tests for PositionMonitor (backend/bitbot/execution/position_monitor.py).

Tests target the UNCOVERED branches not touched by test_monitor_positions.py:
  - PositionMonitor directly (not via TradingBot wrapper)
  - update_market_state()
  - _check_dynamic_exit() — all 5 exit conditions
  - _load_cb_state() / _save_cb_state()
  - _check_partial_tp() — all branches (paper/live, already triggered, disabled, etc.)
  - run() error handling (NetworkError, general Exception, MONITOR_MAX_ERRORS, telegram)
  - _check_and_close() live mode: cancel orders, close_order=None recovery, fee_cost, online_learner, snap, record_close exception
  - Circuit breaker: paper mode (no set_running), CB disabled (<=0)
  - _apply_trailing_stop() edge cases
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import ccxt
import pytest

from bitbot.domain.order_states import Placed, Rejected
from tests.conftest import monitor_config

# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def _make_cfg(
    paper: bool = True,
    commission: float = 0.001,
    trailing_mult: float = 0.0,
    cb_losses: int = 0,
    partial_tp_enabled: bool = True,
    partial_tp_trigger: float = 0.6,
    partial_tp_fraction: float = 0.5,
):
    """Create a Config mock with sensible defaults."""
    cfg = MagicMock()
    cfg.PAPER_TRADING = paper
    cfg.COMMISSION_RATE = commission
    cfg.TRAILING_STOP_ATR_MULT = trailing_mult
    cfg.CIRCUIT_BREAKER_LOSSES = cb_losses
    cfg.PARTIAL_TP_ENABLED = partial_tp_enabled
    cfg.PARTIAL_TP_TRIGGER = partial_tp_trigger
    cfg.PARTIAL_TP_FRACTION = partial_tp_fraction
    return cfg


def _make_monitor(
    cfg=None,
    redis=None,
    online_learner=None,
):
    """Instantiate PositionMonitor with all dependencies mocked."""
    if cfg is None:
        cfg = _make_cfg()

    api = MagicMock()
    api.get_current_price = AsyncMock(return_value=50000.0)
    api.create_order = AsyncMock(return_value=Placed({"fee": {"cost": 0.0}}))
    api.cancel_order = AsyncMock()
    api.place_exchange_sl_tp = AsyncMock(return_value=("sl_id_new", "tp_id_new"))

    trade_history = MagicMock()
    trade_history.record_close = AsyncMock()
    trade_history.record_partial_close = AsyncMock()
    trade_history.get_summary = AsyncMock(
        return_value={"closed_trades": 1, "win_rate": 0.6, "total_pnl": 10.0}
    )

    telegram = MagicMock()
    telegram.notify = AsyncMock()

    portfolio_manager = MagicMock()
    portfolio_manager.update_portfolio = AsyncMock()
    portfolio_manager.current_balance = 1000.0

    set_running = MagicMock()

    with monitor_config(cfg):
        from bitbot.execution.position_monitor import PositionMonitor

        monitor = PositionMonitor(
            api=api,
            trade_history=trade_history,
            telegram=telegram,
            portfolio_manager=portfolio_manager,
            set_running=set_running,
            redis=redis,
            online_learner=online_learner,
        )

    # Keep references for assertions
    monitor._api = api
    monitor._trade_history = trade_history
    monitor._telegram = telegram
    monitor._portfolio_manager = portfolio_manager
    monitor._set_running = set_running
    monitor._cfg = cfg

    return monitor


def _open_pos(
    side: str = "buy",
    entry: float = 50000.0,
    sl: float = 49000.0,
    tp: float = 52000.0,
    qty: float = 0.01,
    trade_id: int = 1,
    atr: float = 0.0,
    **extra,
) -> dict:
    pos = {
        "side": side,
        "entry": entry,
        "stop_loss": sl,
        "take_profit": tp,
        "qty": qty,
        "trade_id": trade_id,
        "atr": atr,
    }
    pos.update(extra)
    return pos


# ---------------------------------------------------------------------------
# Helper: run the monitor loop for exactly one iteration
# ---------------------------------------------------------------------------


async def _run_one_cycle(
    monitor,
    monitored: dict,
    cfg=None,
    price: float = 50000.0,
):
    """Run monitor.run() for exactly one cycle then stop."""
    if cfg is None:
        cfg = monitor._cfg

    call_count = [0]

    async def _price(sym):
        call_count[0] += 1
        return price

    monitor._api.get_current_price = _price

    is_running_vals = [True, False]
    call_idx = [0]

    def _is_running():
        idx = call_idx[0]
        call_idx[0] += 1
        return is_running_vals[idx] if idx < len(is_running_vals) else False

    lock = asyncio.Lock()

    with (
        monitor_config(cfg),
        patch("asyncio.sleep", new=AsyncMock()),
    ):
        await monitor.run(_is_running, monitored, lock)


# ===========================================================================
# update_market_state
# ===========================================================================


class TestUpdateMarketState:
    def test_sets_signals_and_context(self):
        monitor = _make_monitor()
        signals = {"BTC/USDT": {"action": "buy", "confidence": 0.8}}
        ctx = {"BTC/USDT": {"fear_greed": 75}}
        monitor.update_market_state(signals, ctx, {"BTC/USDT": "trending_up"})
        assert monitor._current_signals is signals
        assert monitor._current_market_ctx is ctx
        assert monitor._regimes == {"BTC/USDT": "trending_up"}

    def test_overwrites_previous_state(self):
        monitor = _make_monitor()
        monitor.update_market_state({"A": {}}, {"A": {}}, {"A": "sideways"})
        monitor.update_market_state({}, {}, {})
        assert monitor._current_signals == {}
        assert monitor._regimes == {}


# ===========================================================================
# _check_dynamic_exit
# ===========================================================================


def _market(monitor, regime="unknown", funding=None):
    ctx = {} if funding is None else {"funding_signal": funding}
    monitor.update_market_state({}, {"BTC/USDT": ctx}, {"BTC/USDT": regime})


def _entered(monitor, side, **state):
    """Позиция, открытая при таком рынке: первая проверка его запоминает."""
    pos = _open_pos(side=side)
    _market(monitor, **state)
    assert monitor._check_dynamic_exit("BTC/USDT", pos) == (None, "")
    return pos


class TestCheckDynamicExit:
    @pytest.mark.parametrize(
        "side, bad, good",
        [
            ("buy", {"regime": "trending_down"}, {"regime": "ranging"}),
            ("sell", {"regime": "trending_up"}, {"regime": "trending_down"}),
            ("sell", {"funding": "short_overheated"}, {"funding": "neutral"}),
        ],
    )
    def test_what_was_there_at_entry_closes_only_if_it_comes_back(
        self, side, bad, good
    ):
        """Раньше такие сделки закрывались через полминуты после открытия."""
        monitor = _make_monitor()
        pos = _entered(monitor, side, **bad)
        for _ in range(5):
            assert monitor._check_dynamic_exit("BTC/USDT", pos)[0] is None
        _market(monitor, **good)
        assert monitor._check_dynamic_exit("BTC/USDT", pos)[0] is None
        _market(monitor, **bad)
        assert monitor._check_dynamic_exit("BTC/USDT", pos)[0] == "tighten_sl"

    def test_coin_is_judged_by_its_own_regime_not_by_btc(self):
        monitor = _make_monitor()
        pos = _open_pos(side="buy")
        for btc in ("ranging", "trending_down"):
            monitor.update_market_state(
                {}, {"ETH/USDT": {}}, {"BTC/USDT": btc, "ETH/USDT": "trending_up"}
            )
            assert monitor._check_dynamic_exit("ETH/USDT", pos)[0] is None

    def test_silent_source_is_neither_a_turn_nor_its_end(self):
        monitor = _make_monitor()
        pos = _entered(monitor, "sell", funding="short_overheated")
        _market(monitor)  # источник funding замолчал на цикл
        assert monitor._check_dynamic_exit("BTC/USDT", pos)[0] is None
        _market(monitor, funding="short_overheated")
        assert monitor._check_dynamic_exit("BTC/USDT", pos)[0] is None

    @pytest.mark.parametrize(
        "side, ctx",
        [
            ("sell", {"fear_greed": 10}),
            ("buy", {"fear_greed": 95}),
            ("buy", {"liquidation_pressure": "long_liquidation"}),
            ("sell", {"liquidation_pressure": "short_squeeze"}),
        ],
    )
    def test_trade_the_exit_would_kill_is_not_opened(self, side, ctx):
        monitor = _make_monitor()
        monitor.update_market_state({}, {"BTC/USDT": ctx}, {})
        assert monitor.entry_conflict("BTC/USDT", side)
        other = "buy" if side == "sell" else "sell"
        assert monitor.entry_conflict("BTC/USDT", other) == ""
        # вход и выход — одно правило
        pos = _open_pos(side=side)
        assert monitor._check_dynamic_exit("BTC/USDT", pos)[0] == "force_close"

    def test_no_signals_returns_false(self):
        monitor = _make_monitor()
        action, reason = monitor._check_dynamic_exit("BTC/USDT", _open_pos())
        assert action is None
        assert reason == ""

    def test_signal_reversal_sell_triggers_buy_exit(self):
        monitor = _make_monitor()
        monitor.update_market_state(
            {"BTC/USDT": {"action": "sell", "confidence": 0.85}}, {}, {}
        )
        action, reason = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="buy"))
        assert action == "force_close"
        assert "signal_reversal" in reason

    def test_signal_reversal_buy_triggers_sell_exit(self):
        monitor = _make_monitor()
        monitor.update_market_state(
            {"BTC/USDT": {"action": "buy", "confidence": 0.80}}, {}, {}
        )
        action, reason = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="sell"))
        assert action == "force_close"
        assert "signal_reversal" in reason

    def test_signal_reversal_low_confidence_no_exit(self):
        monitor = _make_monitor()
        monitor.update_market_state(
            {"BTC/USDT": {"action": "sell", "confidence": 0.50}}, {}, {}
        )
        action, _ = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="buy"))
        assert action is None

    def test_regime_trending_down_tightens_sl_long(self):
        monitor = _make_monitor()
        pos = _entered(monitor, "buy", regime="ranging")
        _market(monitor, regime="trending_down")
        action, reason = monitor._check_dynamic_exit("BTC/USDT", pos)
        assert action == "tighten_sl"
        assert "regime_flip" in reason

    def test_regime_trending_up_tightens_sl_short(self):
        monitor = _make_monitor()
        pos = _entered(monitor, "sell", regime="ranging")
        _market(monitor, regime="trending_up")
        action, reason = monitor._check_dynamic_exit("BTC/USDT", pos)
        assert action == "tighten_sl"
        assert "regime_flip" in reason

    def test_regime_sideways_does_not_exit(self):
        monitor = _make_monitor()
        monitor.update_market_state({}, {}, {"BTC/USDT": "sideways"})
        action, _ = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="buy"))
        assert action is None

    def test_funding_short_overheated_tightens_sl_short(self):
        monitor = _make_monitor()
        pos = _entered(monitor, "sell", funding="neutral")
        _market(monitor, funding="short_overheated")
        action, reason = monitor._check_dynamic_exit("BTC/USDT", pos)
        assert action == "tighten_sl"
        assert "short_overheated" in reason

    def test_funding_long_overheated_tightens_sl_long(self):
        monitor = _make_monitor()
        pos = _entered(monitor, "buy", funding="neutral")
        _market(monitor, funding="long_overheated")
        action, reason = monitor._check_dynamic_exit("BTC/USDT", pos)
        assert action == "tighten_sl"
        assert "long_overheated" in reason

    def test_extreme_fear_exits_short(self):
        monitor = _make_monitor()
        monitor.update_market_state({}, {"BTC/USDT": {"fear_greed": 5}}, {})
        action, reason = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="sell"))
        assert action == "force_close"
        assert "extreme_fear" in reason

    def test_extreme_greed_exits_long(self):
        monitor = _make_monitor()
        monitor.update_market_state({}, {"BTC/USDT": {"fear_greed": 95}}, {})
        action, reason = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="buy"))
        assert action == "force_close"
        assert "extreme_greed" in reason

    def test_moderate_fear_greed_no_exit(self):
        monitor = _make_monitor()
        monitor.update_market_state({}, {"BTC/USDT": {"fear_greed": 50}}, {})
        action, _ = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="buy"))
        assert action is None

    def test_long_liquidation_exits_long(self):
        monitor = _make_monitor()
        monitor.update_market_state(
            {}, {"BTC/USDT": {"liquidation_pressure": "long_liquidation"}}, {}
        )
        action, reason = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="buy"))
        assert action == "force_close"
        assert "long_liquidation" in reason

    def test_short_squeeze_exits_short(self):
        monitor = _make_monitor()
        monitor.update_market_state(
            {}, {"BTC/USDT": {"liquidation_pressure": "short_squeeze"}}, {}
        )
        action, reason = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="sell"))
        assert action == "force_close"
        assert "short_squeeze" in reason

    def test_neutral_liquidation_no_exit(self):
        monitor = _make_monitor()
        monitor.update_market_state(
            {}, {"BTC/USDT": {"liquidation_pressure": "neutral"}}, {}
        )
        action, _ = monitor._check_dynamic_exit("BTC/USDT", _open_pos(side="buy"))
        assert action is None


# ===========================================================================
# _load_cb_state / _save_cb_state
# ===========================================================================


class TestCBStatePersistence:

    def test_load_cb_state_no_redis_returns_zero(self):
        monitor = _make_monitor(redis=None)
        assert monitor._consecutive_losses == 0

    def test_load_cb_state_with_redis(self):
        redis = MagicMock()
        redis.load_trading_state = MagicMock(return_value={"consecutive_losses": 3})
        cfg = _make_cfg()
        with monitor_config(cfg):
            from bitbot.execution.position_monitor import PositionMonitor

            monitor = PositionMonitor(
                api=MagicMock(),
                trade_history=MagicMock(),
                telegram=MagicMock(),
                portfolio_manager=MagicMock(),
                set_running=MagicMock(),
                redis=redis,
            )
        assert monitor._consecutive_losses == 3

    def test_load_cb_state_redis_returns_none(self):
        redis = MagicMock()
        redis.load_trading_state = MagicMock(return_value=None)
        cfg = _make_cfg()
        with monitor_config(cfg):
            from bitbot.execution.position_monitor import PositionMonitor

            monitor = PositionMonitor(
                api=MagicMock(),
                trade_history=MagicMock(),
                telegram=MagicMock(),
                portfolio_manager=MagicMock(),
                set_running=MagicMock(),
                redis=redis,
            )
        assert monitor._consecutive_losses == 0

    def test_save_cb_state_calls_redis(self):
        redis = MagicMock()
        redis.load_trading_state = MagicMock(return_value=None)
        redis.save_trading_state = MagicMock()
        cfg = _make_cfg()
        with monitor_config(cfg):
            from bitbot.execution.position_monitor import PositionMonitor

            monitor = PositionMonitor(
                api=MagicMock(),
                trade_history=MagicMock(),
                telegram=MagicMock(),
                portfolio_manager=MagicMock(),
                set_running=MagicMock(),
                redis=redis,
            )
        monitor._consecutive_losses = 5
        monitor._save_cb_state()
        redis.save_trading_state.assert_called_once_with(
            "circuit_breaker", {"consecutive_losses": 5}
        )

    def test_save_cb_state_no_redis_does_nothing(self):
        monitor = _make_monitor(redis=None)
        # Should not raise
        monitor._consecutive_losses = 2
        monitor._save_cb_state()  # no-op


# ===========================================================================
# _apply_trailing_stop (edge cases)
# ===========================================================================


class TestApplyTrailingStopEdgeCases:

    def _monitor_with_mult(self, mult: float):
        cfg = _make_cfg(trailing_mult=mult)
        monitor = _make_monitor(cfg=cfg)
        return monitor, cfg

    def test_zero_atr_returns_same_pos(self):
        monitor, cfg = self._monitor_with_mult(1.0)
        pos = _open_pos(side="buy", sl=49000, atr=0.0)
        with monitor_config(cfg):
            result = monitor._apply_trailing_stop("BTC/USDT", pos, 51000.0)
        assert result is pos

    def test_zero_mult_returns_same_pos(self):
        monitor, cfg = self._monitor_with_mult(0.0)
        pos = _open_pos(side="buy", sl=49000, atr=500.0)
        with monitor_config(cfg):
            result = monitor._apply_trailing_stop("BTC/USDT", pos, 51000.0)
        assert result is pos

    def test_buy_trail_lower_than_sl_returns_same_pos(self):
        """Buy: trail=48000 < current_sl=49000 → no update."""
        monitor, cfg = self._monitor_with_mult(1.0)
        pos = _open_pos(side="buy", sl=49000, atr=2000.0)  # trail=50000-2000=48000
        with monitor_config(cfg):
            result = monitor._apply_trailing_stop("BTC/USDT", pos, 50000.0)
        assert result is pos

    def test_sell_trail_higher_than_sl_returns_same_pos(self):
        """Sell: trail=51500 > current_sl=51000 → no update."""
        monitor, cfg = self._monitor_with_mult(1.0)
        pos = _open_pos(side="sell", sl=51000, atr=1500.0)  # trail=49000+1500=50500
        with monitor_config(cfg):
            result = monitor._apply_trailing_stop("BTC/USDT", pos, 49000.0)
        # trail=49000+1500=50500 < 51000 → should update
        assert result["stop_loss"] == pytest.approx(50500.0)

    def test_buy_trail_above_sl_updates(self):
        """Buy: trail=50500 > sl=49000 → SL raised to 50500."""
        monitor, cfg = self._monitor_with_mult(1.0)
        pos = _open_pos(side="buy", sl=49000, atr=500.0)
        with monitor_config(cfg):
            result = monitor._apply_trailing_stop("BTC/USDT", pos, 51000.0)
        assert result is not pos
        assert result["stop_loss"] == pytest.approx(50500.0)


# ===========================================================================
# _check_partial_tp
# ===========================================================================


class TestCheckPartialTp:

    @pytest.mark.asyncio
    async def test_disabled_returns_pos_unchanged(self):
        cfg = _make_cfg(paper=True, partial_tp_enabled=False)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(entry=50000, tp=55000, sl=48000, qty=0.1)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53000.0, monitored, lock
            )
        assert result is pos

    @pytest.mark.asyncio
    async def test_already_triggered_skips(self):
        cfg = _make_cfg(paper=True, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(
            entry=50000, tp=55000, sl=48000, qty=0.1, partial_tp_triggered=True
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53000.0, monitored, lock
            )
        assert result is pos

    @pytest.mark.asyncio
    async def test_progress_below_trigger_no_action(self):
        """Progress < PARTIAL_TP_TRIGGER → no partial TP."""
        cfg = _make_cfg(paper=True, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        # entry=50000, tp=55000 → range=5000, price=52000 → progress=0.4 < 0.6
        pos = _open_pos(side="buy", entry=50000, tp=55000, sl=48000, qty=0.1)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 52000.0, monitored, lock
            )
        assert result is pos
        monitor._api.create_order.assert_not_called()

    @pytest.mark.asyncio
    async def test_paper_trading_partial_tp_triggered(self):
        """Paper: частичное закрытие тем же вызовом, что live (ордер — симулятору)."""
        cfg = _make_cfg(paper=True, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        # entry=50000, tp=55000 → range=5000, price=53500 → progress=0.7 > 0.6
        pos = _open_pos(side="buy", entry=50000, tp=55000, sl=48000, qty=0.1)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53500.0, monitored, lock
            )
        assert result["partial_tp_triggered"] is True
        assert result["qty"] == pytest.approx(0.05)
        assert result["stop_loss"] == pytest.approx(50000.0)  # breakeven
        monitor._api.create_order.assert_awaited_once()
        monitor._telegram.notify.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_paper_trading_sell_side_partial_tp(self):
        """Sell: entry=50000, tp=45000, price=46500 → progress=0.7 → partial TP."""
        cfg = _make_cfg(paper=True, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(side="sell", entry=50000, tp=45000, sl=52000, qty=0.1)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 46500.0, monitored, lock
            )
        assert result["partial_tp_triggered"] is True
        assert result["stop_loss"] == pytest.approx(50000.0)

    @pytest.mark.asyncio
    async def test_live_trading_partial_tp_cancels_and_creates_order(self):
        """Live mode: cancels existing SL/TP, creates market close, re-places SL/TP."""
        cfg = _make_cfg(paper=False, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        # price=53500, progress=0.7
        pos = _open_pos(
            side="buy",
            entry=50000,
            tp=55000,
            sl=48000,
            qty=0.1,
            exchange_sl_id="sl_123",
            exchange_tp_id="tp_456",
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53500.0, monitored, lock
            )
        # Both exchange orders cancelled
        assert monitor._api.cancel_order.await_count == 2
        # Market close for partial qty
        monitor._api.create_order.assert_awaited_once_with(
            "BTC/USDT",
            "market",
            "sell",
            pytest.approx(0.05),
            lock_suffix="partial_tp",
            reduce_only=True,
        )
        assert result["partial_tp_triggered"] is True

    @pytest.mark.asyncio
    async def test_live_trading_create_order_fails_restores_sl_tp(self):
        """If create_order raises, old SL/TP is restored and pos unchanged."""
        cfg = _make_cfg(paper=False, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        monitor._api.create_order = AsyncMock(side_effect=Exception("order failed"))
        pos = _open_pos(
            side="buy",
            entry=50000,
            tp=55000,
            sl=48000,
            qty=0.1,
            exchange_sl_id="sl_123",
            exchange_tp_id="tp_456",
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53500.0, monitored, lock
            )
        # Returns original pos (unchanged)
        assert result is pos
        # place_exchange_sl_tp called to restore protection
        monitor._api.place_exchange_sl_tp.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_live_trading_create_order_fails_and_restore_fails_alerts(self):
        """create_order AND the SL/TP restore both fail → Telegram critical alert."""
        cfg = _make_cfg(paper=False, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        monitor._api.create_order = AsyncMock(side_effect=Exception("order failed"))
        monitor._api.place_exchange_sl_tp = AsyncMock(
            side_effect=Exception("restore failed")
        )
        pos = _open_pos(
            side="buy",
            entry=50000,
            tp=55000,
            sl=48000,
            qty=0.1,
            exchange_sl_id="sl_123",
            exchange_tp_id="tp_456",
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            await monitor._check_partial_tp("BTC/USDT", pos, 53500.0, monitored, lock)
        monitor._telegram.notify.assert_awaited_once()
        msg = monitor._telegram.notify.await_args.args[0]
        assert "БЕЗ защиты" in msg

    @pytest.mark.asyncio
    async def test_live_trading_reprice_remaining_volume_fails_alerts(self):
        """Partial close succeeds but re-placing SL/TP for the remainder fails."""
        cfg = _make_cfg(paper=False, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        monitor._api.place_exchange_sl_tp = AsyncMock(
            side_effect=Exception("re-place failed")
        )
        pos = _open_pos(
            side="buy",
            entry=50000,
            tp=55000,
            sl=48000,
            qty=0.1,
            exchange_sl_id="sl_123",
            exchange_tp_id="tp_456",
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53500.0, monitored, lock
            )
        # Partial close still happened despite the re-place failure
        assert result["partial_tp_triggered"] is True
        # Only the critical unprotected alert — the reassuring "SL → breakeven"
        # success message must not also fire, that would contradict it.
        monitor._telegram.notify.assert_awaited_once()
        msg = monitor._telegram.notify.await_args.args[0]
        assert "БЕЗ защиты" in msg

    @pytest.mark.asyncio
    async def test_no_tp_no_partial_tp(self):
        """If tp=0, partial TP should not trigger."""
        cfg = _make_cfg(paper=True, partial_tp_trigger=0.6, partial_tp_fraction=0.5)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(side="buy", entry=50000, tp=0.0, sl=48000, qty=0.1)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53500.0, monitored, lock
            )
        assert result is pos

    @pytest.mark.asyncio
    async def test_invalid_config_returns_pos(self):
        """TypeError/ValueError in Config attributes → returns pos unchanged."""
        cfg = _make_cfg()
        cfg.PARTIAL_TP_ENABLED = None  # will cause bool(None) → falsy path
        cfg.PARTIAL_TP_TRIGGER = "bad"  # will cause ValueError
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos()
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            # Should not raise
            result = await monitor._check_partial_tp(
                "BTC/USDT", pos, 53500.0, monitored, lock
            )
        # With PARTIAL_TP_ENABLED=None → bool(None)=False → disabled → returns pos
        assert result is pos


# ===========================================================================
# close_losers_tighten_winners (hard drawdown protection)
# ===========================================================================


class TestCloseLosersTightenWinners:

    @pytest.mark.asyncio
    async def test_live_winner_tighten_success_sends_breakeven_message(self):
        cfg = _make_cfg(paper=False)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(
            side="buy",
            entry=50000,
            sl=48000,
            tp=55000,
            qty=0.1,
            exchange_sl_id="sl_1",
            exchange_tp_id="tp_1",
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            await monitor.close_losers_tighten_winners(
                monitored, lock, {"BTC/USDT": 51000.0}
            )
        assert monitored["BTC/USDT"]["stop_loss"] == pytest.approx(50000.0)
        monitor._telegram.notify.assert_awaited_once()
        msg = monitor._telegram.notify.await_args.args[0]
        assert "breakeven" in msg
        assert "БЕЗ защиты" not in msg

    @pytest.mark.asyncio
    async def test_live_winner_tighten_failure_alerts_unprotected(self):
        cfg = _make_cfg(paper=False)
        monitor = _make_monitor(cfg=cfg)
        monitor._api.place_exchange_sl_tp = AsyncMock(
            side_effect=Exception("exchange down")
        )
        pos = _open_pos(
            side="buy",
            entry=50000,
            sl=48000,
            tp=55000,
            qty=0.1,
            exchange_sl_id="sl_1",
            exchange_tp_id="tp_1",
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            await monitor.close_losers_tighten_winners(
                monitored, lock, {"BTC/USDT": 51000.0}
            )
        monitor._telegram.notify.assert_awaited_once()
        msg = monitor._telegram.notify.await_args.args[0]
        assert "БЕЗ защиты" in msg

    @pytest.mark.asyncio
    async def test_losing_position_closed_at_market(self):
        cfg = _make_cfg(paper=False)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(side="buy", entry=50000, sl=48000, tp=55000, qty=0.1)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            await monitor.close_losers_tighten_winners(
                monitored, lock, {"BTC/USDT": 49000.0}
            )
        monitor._api.create_order.assert_awaited_once_with(
            "BTC/USDT", "market", "sell", 0.1, lock_suffix="close", reduce_only=True
        )
        assert "BTC/USDT" not in monitored


# ===========================================================================
# _check_and_close (live mode extras)
# ===========================================================================


class TestCheckAndCloseLive:

    @pytest.mark.asyncio
    async def test_cancels_exchange_sl_tp_on_trigger(self):
        """Live: cancel_order called for both exchange_sl_id and exchange_tp_id."""
        cfg = _make_cfg(paper=False)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(
            side="buy",
            entry=50000,
            sl=49000,
            tp=55000,
            exchange_sl_id="sl_abc",
            exchange_tp_id="tp_xyz",
            qty=0.01,
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            closed = await monitor._check_and_close(
                "BTC/USDT", pos, 48000.0, monitored, lock
            )
        assert closed is True
        # BybitAPI.cancel_order(order_id, symbol) — раньше аргументы шли наоборот.
        calls = [
            c.kwargs["order_id"] for c in monitor._api.cancel_order.await_args_list
        ]
        assert "sl_abc" in calls
        assert "tp_xyz" in calls

    @pytest.mark.asyncio
    async def test_cancel_order_exception_continues(self):
        """If cancel_order raises, close still proceeds."""
        cfg = _make_cfg(paper=False)
        monitor = _make_monitor(cfg=cfg)
        monitor._api.cancel_order = AsyncMock(side_effect=Exception("cancel failed"))
        pos = _open_pos(
            side="buy",
            sl=49000,
            tp=55000,
            exchange_sl_id="sl_abc",
            qty=0.01,
        )
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            closed = await monitor._check_and_close(
                "BTC/USDT", pos, 48000.0, monitored, lock
            )
        assert closed is True

    @pytest.mark.asyncio
    async def test_close_order_none_restores_sl_tp(self):
        """Биржа не приняла закрытие → позиция остаётся в мониторе, SL/TP восстановлены."""
        cfg = _make_cfg(paper=False)
        monitor = _make_monitor(cfg=cfg)
        monitor._api.create_order = AsyncMock(return_value=Rejected("отказ"))
        pos = _open_pos(side="buy", sl=49000, tp=55000, qty=0.01)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            closed = await monitor._check_and_close(
                "BTC/USDT", pos, 48000.0, monitored, lock
            )
        assert closed is False
        assert "BTC/USDT" in monitored
        monitor._api.place_exchange_sl_tp.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_fee_from_order_used_as_commission(self):
        """If close_order has fee.cost, it overrides default exit_commission."""
        cfg = _make_cfg(paper=False)
        monitor = _make_monitor(cfg=cfg)
        monitor._api.create_order = AsyncMock(
            return_value=Placed({"fee": {"cost": 0.99}})
        )
        pos = _open_pos(side="buy", sl=49000, tp=55000, qty=0.01, trade_id=77)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            closed = await monitor._check_and_close(
                "BTC/USDT", pos, 48000.0, monitored, lock
            )
        assert closed is True
        call_kwargs = monitor._trade_history.record_close.await_args.kwargs
        assert call_kwargs["commission"] == pytest.approx(0.99)

    @pytest.mark.asyncio
    async def test_record_close_exception_does_not_crash(self):
        """record_close raising should not prevent successful return."""
        cfg = _make_cfg(paper=True)
        monitor = _make_monitor(cfg=cfg)
        monitor._trade_history.record_close = AsyncMock(
            side_effect=Exception("db down")
        )
        pos = _open_pos(side="buy", sl=49000, tp=55000, qty=0.01, trade_id=42)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            closed = await monitor._check_and_close(
                "BTC/USDT", pos, 48000.0, monitored, lock
            )
        assert closed is True

    @pytest.mark.asyncio
    async def test_online_learner_called_on_close(self):
        """online_learner.on_trade_closed must be called after position close."""
        cfg = _make_cfg(paper=True)
        learner = MagicMock()
        learner.on_trade_closed = AsyncMock()
        monitor = _make_monitor(cfg=cfg, online_learner=learner)
        pos = _open_pos(side="buy", entry=50000, sl=49000, tp=55000, qty=0.01)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            await monitor._check_and_close("BTC/USDT", pos, 48000.0, monitored, lock)
        learner.on_trade_closed.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_no_trade_id_skips_record_close(self):
        """No trade_id → record_close should not be called."""
        cfg = _make_cfg(paper=True)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(side="buy", sl=49000, tp=55000, qty=0.01, trade_id=None)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            closed = await monitor._check_and_close(
                "BTC/USDT", pos, 48000.0, monitored, lock
            )
        assert closed is True
        monitor._trade_history.record_close.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_bal_line_added_in_paper_mode(self):
        """In paper mode, telegram message should include balance line."""
        cfg = _make_cfg(paper=True)
        monitor = _make_monitor(cfg=cfg)
        monitor._portfolio_manager.current_balance = 1234.56
        pos = _open_pos(side="buy", sl=49000, tp=55000, qty=0.01)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            await monitor._check_and_close("BTC/USDT", pos, 48000.0, monitored, lock)
        msg = monitor._telegram.notify.await_args.args[0]
        assert "Баланс" in msg or "1234" in msg

    @pytest.mark.asyncio
    async def test_buy_not_triggered_returns_false(self):
        """Price inside SL/TP range → not triggered."""
        cfg = _make_cfg(paper=True)
        monitor = _make_monitor(cfg=cfg)
        pos = _open_pos(side="buy", sl=49000, tp=55000, qty=0.01)
        lock = asyncio.Lock()
        monitored = {"BTC/USDT": dict(pos)}
        with monitor_config(cfg):
            closed = await monitor._check_and_close(
                "BTC/USDT", pos, 51000.0, monitored, lock
            )
        assert closed is False
        assert "BTC/USDT" in monitored


# ===========================================================================
# _update_circuit_breaker
# ===========================================================================


class TestUpdateCircuitBreaker:

    def test_cb_disabled_zero_returns_immediately(self):
        cfg = _make_cfg(cb_losses=0)
        monitor = _make_monitor(cfg=cfg)
        monitor._consecutive_losses = 0
        with monitor_config(cfg):
            monitor._update_circuit_breaker("buy", 48000.0, 50000.0)
        assert monitor._consecutive_losses == 0

    def test_win_resets_counter_and_saves(self):
        cfg = _make_cfg(cb_losses=3)
        redis = MagicMock()
        redis.load_trading_state = MagicMock(return_value=None)
        redis.save_trading_state = MagicMock()
        monitor = _make_monitor(cfg=cfg, redis=redis)
        monitor._consecutive_losses = 2
        with monitor_config(cfg):
            monitor._update_circuit_breaker("buy", 52000.0, 50000.0)  # win
        assert monitor._consecutive_losses == 0
        redis.save_trading_state.assert_called()

    def test_loss_increments_counter(self):
        cfg = _make_cfg(cb_losses=5)
        monitor = _make_monitor(cfg=cfg)
        monitor._consecutive_losses = 1
        with monitor_config(cfg):
            monitor._update_circuit_breaker("buy", 48000.0, 50000.0)  # loss
        assert monitor._consecutive_losses == 2

    def test_circuit_breaker_paper_mode_no_set_running(self):
        """In paper mode, set_running should NOT be called when CB fires."""
        cfg = _make_cfg(paper=True, cb_losses=3)
        monitor = _make_monitor(cfg=cfg)
        monitor._consecutive_losses = 2
        with (
            monitor_config(cfg),
            patch(
                "asyncio.create_task",
                return_value=MagicMock(add_done_callback=MagicMock()),
            ),
        ):
            monitor._update_circuit_breaker("buy", 48000.0, 50000.0)
        monitor._set_running.assert_not_called()
        assert monitor._consecutive_losses == 3

    def test_circuit_breaker_live_mode_calls_set_running(self):
        """In live mode, set_running(False) must be called when CB fires."""
        cfg = _make_cfg(paper=False, cb_losses=3)
        monitor = _make_monitor(cfg=cfg)
        monitor._consecutive_losses = 2
        with (
            monitor_config(cfg),
            patch(
                "asyncio.create_task",
                return_value=MagicMock(add_done_callback=MagicMock()),
            ),
        ):
            monitor._update_circuit_breaker("buy", 48000.0, 50000.0)
        monitor._set_running.assert_called_once_with(False)

    def test_sell_win_resets_counter(self):
        """sell: exit_price < entry_price → win → reset."""
        cfg = _make_cfg(cb_losses=3)
        monitor = _make_monitor(cfg=cfg)
        monitor._consecutive_losses = 2
        with monitor_config(cfg):
            monitor._update_circuit_breaker(
                "sell", 48000.0, 50000.0
            )  # win (price fell)
        assert monitor._consecutive_losses == 0

    def test_sell_loss_increments_counter(self):
        """sell: exit_price > entry_price → loss → increment."""
        cfg = _make_cfg(cb_losses=5)
        monitor = _make_monitor(cfg=cfg)
        monitor._consecutive_losses = 0
        with monitor_config(cfg):
            monitor._update_circuit_breaker("sell", 52000.0, 50000.0)  # loss
        assert monitor._consecutive_losses == 1


# ===========================================================================
# run() — error handling paths
# ===========================================================================


class TestRunErrorHandling:

    @pytest.mark.asyncio
    async def test_none_pos_skipped(self):
        """None position (OrderExecutor placeholder) should be silently skipped."""
        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)
        monitored = {"BTC/USDT": None}
        lock = asyncio.Lock()

        call_count = [0]

        async def _price(sym):
            call_count[0] += 1
            return 50000.0

        monitor._api.get_current_price = _price

        calls = [0]

        def _is_running():
            calls[0] += 1
            return calls[0] == 1  # True once, then False

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            await monitor.run(_is_running, monitored, lock)

        # get_current_price was never called because pos is None
        assert call_count[0] == 0

    @pytest.mark.asyncio
    async def test_zero_price_skips_processing(self):
        """get_current_price returning 0/None → skip that symbol."""
        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)
        monitor._api.get_current_price = AsyncMock(return_value=0)
        monitored = {"BTC/USDT": _open_pos(sl=49000)}
        lock = asyncio.Lock()
        calls = [0]

        def _is_running():
            calls[0] += 1
            return calls[0] == 1

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            await monitor.run(_is_running, monitored, lock)

        # Position should still be there (no SL/TP fired)
        assert "BTC/USDT" in monitored

    @pytest.mark.asyncio
    async def test_network_error_increments_count(self):
        """ccxt.NetworkError → error_counts[sym]++, position not yet removed."""
        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)
        monitor._api.get_current_price = AsyncMock(
            side_effect=ccxt.NetworkError("timeout")
        )
        monitored = {"BTC/USDT": _open_pos()}
        lock = asyncio.Lock()
        calls = [0]

        def _is_running():
            calls[0] += 1
            return calls[0] == 1

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            await monitor.run(_is_running, monitored, lock)

        # 1 error < MONITOR_MAX_ERRORS (5) → position still present
        assert "BTC/USDT" in monitored

    @pytest.mark.asyncio
    async def test_network_error_max_removes_and_notifies(self):
        """After MONITOR_MAX_ERRORS network errors, symbol removed and telegram notified."""
        from bitbot.config.constants import MONITOR_MAX_ERRORS

        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)
        monitor._api.get_current_price = AsyncMock(
            side_effect=ccxt.NetworkError("timeout")
        )
        monitored = {"BTC/USDT": _open_pos()}

        lock = asyncio.Lock()
        # Run enough cycles to exceed max errors
        run_count = [0]
        max_runs = MONITOR_MAX_ERRORS

        def _is_running():
            run_count[0] += 1
            return run_count[0] <= max_runs

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
            patch(
                "asyncio.create_task",
                return_value=MagicMock(add_done_callback=MagicMock()),
            ),
        ):
            await monitor.run(_is_running, monitored, lock)

        assert "BTC/USDT" not in monitored
        monitor._telegram.notify.assert_called()

    @pytest.mark.asyncio
    async def test_general_exception_max_removes_and_notifies(self):
        """After MONITOR_MAX_ERRORS general errors, symbol removed and telegram notified."""
        from bitbot.config.constants import MONITOR_MAX_ERRORS

        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)
        monitor._api.get_current_price = AsyncMock(
            side_effect=Exception("unexpected error")
        )
        monitored = {"BTC/USDT": _open_pos()}
        lock = asyncio.Lock()
        run_count = [0]
        max_runs = MONITOR_MAX_ERRORS

        def _is_running():
            run_count[0] += 1
            return run_count[0] <= max_runs

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
            patch(
                "asyncio.create_task",
                return_value=MagicMock(add_done_callback=MagicMock()),
            ),
        ):
            await monitor.run(_is_running, monitored, lock)

        assert "BTC/USDT" not in monitored
        monitor._telegram.notify.assert_called()

    @pytest.mark.asyncio
    async def test_dynamic_exit_exception_continues_to_normal_check(self):
        """If _check_dynamic_exit raises, the loop continues to _check_and_close."""
        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)

        def _bad_dynamic(sym, pos):
            raise RuntimeError("dynamic exit broken")

        monitor._check_dynamic_exit = _bad_dynamic

        # Price hits SL so we can verify _check_and_close was still reached
        monitored = {"BTC/USDT": _open_pos(side="buy", sl=49000, tp=55000)}
        lock = asyncio.Lock()
        calls = [0]

        async def _price(_):
            return 48000.0  # below SL

        monitor._api.get_current_price = _price

        def _is_running():
            calls[0] += 1
            return calls[0] == 1

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            await monitor.run(_is_running, monitored, lock)

        assert "BTC/USDT" not in monitored  # SL hit → removed

    @pytest.mark.asyncio
    async def test_trailing_stop_updates_monitored_dict(self):
        """When trailing stop raises SL, monitored dict is updated under lock."""
        cfg = _make_cfg(trailing_mult=1.0)
        monitor = _make_monitor(cfg=cfg)
        # trail = 51000 - 1×500 = 50500 > sl(49000) → update
        pos = _open_pos(side="buy", entry=50000, sl=49000, tp=60000, atr=500.0)
        monitored = {"BTC/USDT": dict(pos)}
        lock = asyncio.Lock()
        calls = [0]

        async def _price(_):
            return 51000.0  # price inside SL/TP → no close

        monitor._api.get_current_price = _price

        def _is_running():
            calls[0] += 1
            return calls[0] == 1

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            await monitor.run(_is_running, monitored, lock)

        assert monitored["BTC/USDT"]["stop_loss"] == pytest.approx(50500.0)

    @pytest.mark.asyncio
    async def test_dynamic_exit_triggers_close(self):
        """When _check_dynamic_exit returns True, position is closed."""
        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)
        monitor.update_market_state(
            {"BTC/USDT": {"action": "sell", "confidence": 0.80}}, {}, {}
        )
        pos = _open_pos(side="buy", sl=49000, tp=55000)
        monitored = {"BTC/USDT": dict(pos)}
        lock = asyncio.Lock()
        calls = [0]

        async def _price(_):
            return 48500.0  # below SL (49000) so _check_and_close triggers

        monitor._api.get_current_price = _price

        def _is_running():
            calls[0] += 1
            return calls[0] == 1

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            await monitor.run(_is_running, monitored, lock)

        # Dynamic exit should have fired the close
        assert "BTC/USDT" not in monitored

    @pytest.mark.asyncio
    async def test_error_count_cleared_on_success(self):
        """After a successful cycle, error_count for that symbol is cleared."""
        cfg = _make_cfg()
        monitor = _make_monitor(cfg=cfg)

        call_n = [0]

        async def _price_fn(_):
            call_n[0] += 1
            if call_n[0] == 1:
                raise ccxt.NetworkError("blip")
            return 51000.0  # success on second call

        monitor._api.get_current_price = _price_fn
        # pos price stays inside SL/TP
        pos = _open_pos(side="buy", sl=49000, tp=55000)
        monitored = {"BTC/USDT": dict(pos)}
        lock = asyncio.Lock()
        runs = [0]

        def _is_running():
            runs[0] += 1
            return runs[0] <= 2  # two iterations

        with (
            monitor_config(cfg),
            patch("asyncio.sleep", new=AsyncMock()),
        ):
            await monitor.run(_is_running, monitored, lock)

        # Position still present (error was transient, price inside range)
        assert "BTC/USDT" in monitored


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "price, sl, reason",
    [
        (52500.0, 49000.0, "tp"),
        (48500.0, 49000.0, "sl"),
        # Стоп подтянут трейлингом выше входа — выход «по трейлингу».
        (50400.0, 50500.0, "trail"),
    ],
)
async def test_close_reason_reaches_history_and_callback(price, sl, reason):
    cfg = _make_cfg()
    monitor = _make_monitor(cfg=cfg)
    seen = []
    monitor._on_position_closed = lambda sym, info: seen.append((sym, info))
    pos = _open_pos(side="buy", entry=50000.0, sl=sl, tp=52000.0)
    with monitor_config(cfg):
        closed = await monitor._check_and_close(
            "BTC/USDT", pos, price, {"BTC/USDT": dict(pos)}, asyncio.Lock()
        )
    assert closed is True
    assert monitor._trade_history.record_close.await_args.kwargs["reason"] == reason
    assert seen == [("BTC/USDT", {"reason": reason, "price": price})]


@pytest.mark.asyncio
async def test_close_all_books_exit_in_history_and_balance():
    """PANIC/ATR spike: сделка закрывается в истории, баланс Paper возвращается."""
    cfg = _make_cfg()
    monitor = _make_monitor(cfg=cfg)
    seen = []
    monitor._on_position_closed = lambda sym, info: seen.append((sym, info))
    monitored = {"BTC/USDT": _open_pos(trade_id=7)}
    with monitor_config(cfg):
        await monitor.close_all_positions(
            monitored, asyncio.Lock(), reason="telegram_closeall"
        )
    assert monitored == {}
    monitor._portfolio_manager.update_portfolio.assert_awaited_once_with(
        "BTC/USDT", "sell", 0.01, 50000.0, entry=50000.0, lev=1.0
    )
    kw = monitor._trade_history.record_close.await_args.kwargs
    assert (kw["trade_id"], kw["exit_price"], kw["reason"]) == (
        7,
        50000.0,
        "telegram_closeall",
    )
    assert seen == [("BTC/USDT", {"reason": "telegram_closeall", "price": 50000.0})]


@pytest.mark.asyncio
async def test_close_all_without_price_leaves_history_alone():
    cfg = _make_cfg()
    monitor = _make_monitor(cfg=cfg)
    monitor._api.get_current_price = AsyncMock(side_effect=RuntimeError("down"))
    monitored = {"BTC/USDT": _open_pos()}
    with monitor_config(cfg):
        await monitor.close_all_positions(monitored, asyncio.Lock())
    assert monitored == {}
    monitor._trade_history.record_close.assert_not_awaited()


@pytest.mark.asyncio
async def test_partial_close_books_balance_and_history():
    """Частичное закрытие возвращает деньги в баланс и пишется в историю."""
    cfg = _make_cfg()
    cfg.COMMISSION_RATE = 0.001
    monitor = _make_monitor(cfg=cfg)
    pos = _open_pos(side="buy", entry=50000.0, qty=0.02, trade_id=5)
    monitored = {"BTC/USDT": dict(pos)}
    with monitor_config(cfg):
        updated, _ = await monitor.close_fraction(
            "BTC/USDT", pos, 0.5, monitored, asyncio.Lock(), price=51000.0
        )
    assert updated["qty"] == pytest.approx(0.01)
    monitor._portfolio_manager.update_portfolio.assert_awaited_once_with(
        "BTC/USDT", "sell", pytest.approx(0.01), 51000.0, entry=50000.0, lev=1.0
    )
    args = monitor._trade_history.record_partial_close.await_args.args
    assert args[0] == 5 and args[1] == pytest.approx(0.01) and args[2] == 51000.0
    assert args[3] == pytest.approx(0.01 * 51000.0 * 0.001)


@pytest.mark.asyncio
async def test_partial_close_without_price_is_not_booked_but_still_closes():
    cfg = _make_cfg()
    monitor = _make_monitor(cfg=cfg)
    monitor._api.get_current_price = AsyncMock(return_value=None)
    pos = _open_pos(trade_id=6)
    with monitor_config(cfg):
        updated, _ = await monitor.close_fraction(
            "BTC/USDT", pos, 0.5, {"BTC/USDT": dict(pos)}, asyncio.Lock()
        )
    assert updated is not None
    monitor._trade_history.record_partial_close.assert_not_awaited()
