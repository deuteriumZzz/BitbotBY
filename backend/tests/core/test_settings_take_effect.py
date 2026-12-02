"""Настройки «Риска» меняют саму сделку, а не только сохранённое число.

Раньше ползунок риска, потолок позиции и «уменьшать при просадке» сохранялись, но на
размер сделки не влияли: расчёт читал значения, с которыми бот запустился.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bitbot.config.runtime import RuntimeConfig
from bitbot.config.settings import Config
from bitbot.execution.order_executor import OrderExecutor
from bitbot.workers.cycle import CycleRunner
from tests.infra.test_bot_bus import FakeRedis


@pytest.fixture
def rc():
    return RuntimeConfig(MagicMock(redis_client=FakeRedis()))


@pytest.fixture
def executor(rc):
    ex = OrderExecutor.__new__(OrderExecutor)
    ex._runtime_config = rc
    ex._risk_manager = MagicMock()
    ex._get_current_regime = lambda: "ranging"
    ex._peak_balance = 0.0
    ex._api = MagicMock()
    return ex


def _dollars(ex, **top) -> float:
    return ex._size_position(top, 10_000.0, 0.5, 0, 100.0) * 100.0


def test_trade_size_follows_the_slider(rc, executor):
    sizes = []
    for share in (0.01, 0.02, 0.04):
        assert rc.set_risk_per_trade(share)
        sizes.append(_dollars(executor))
    assert sizes == pytest.approx([100.0, 200.0, 400.0])


def test_portfolio_weights_are_limited_by_the_slider(rc):
    runner = CycleRunner(
        MagicMock(),
        MagicMock(),
        MagicMock(),
        MagicMock(),
        lambda: "ranging",
        rc.get_risk_per_trade,
    )
    rc.set_risk_per_trade(0.01)
    recs = runner.optimize_allocation([{"symbol": "BTC/USDT", "action": "buy"}], {})
    assert recs[0]["alloc_fraction"] == 0.01


def test_position_cap_is_respected(rc, executor):
    rc.set_risk_per_trade(0.1)
    with patch.object(Config, "MAX_POSITION_SIZE", 0.03):
        assert _dollars(executor) == pytest.approx(300.0)


def test_drawdown_switch_works_without_restart(rc, executor):
    executor._drawdown_scale(10_000.0)  # пик
    rc.set_drawdown_scale_enabled(True)
    assert executor._drawdown_scale(7_000.0) == Config.DRAWDOWN_SCALE_FACTOR
    rc.set_drawdown_scale_enabled(False)
    assert executor._drawdown_scale(7_000.0) == 1.0


async def test_profile_volume_floor_is_used_at_entry(rc, executor):
    executor._api.exchange.fetch_ticker = AsyncMock(
        return_value={"bid": 1.0, "ask": 1.0, "quoteVolume": 700_000.0}
    )
    rc.apply_market_profile("meme")  # от $500 тыс.
    assert await executor._check_liquidity("X/USDT", 1.0)
    rc.apply_market_profile("altcoin")  # от $1 млн
    assert not await executor._check_liquidity("X/USDT", 1.0)
    rc.apply_market_profile("bluechip")
    rc.set_coin_pick("bluechip", {"min_volume": 0})  # порога нет — общий, а не «любой»
    assert not await executor._check_liquidity("X/USDT", 1.0)
