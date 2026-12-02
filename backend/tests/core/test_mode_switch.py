"""Paper → Live на ходу: бот берёт числа реального счёта, а не виртуального."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from bitbot.config.settings import Config
from bitbot.risk.manager import RiskManager
from tests.core.test_monitor_positions import make_bot
from tests.infra.test_bot_bus import FakeRedis


@pytest.fixture
def bot(monkeypatch):
    monkeypatch.setattr(Config, "MAX_CORRELATION", 0.7)
    monkeypatch.setattr(Config, "MAX_CORRELATION_PAPER", 0.95)
    monkeypatch.setattr(Config, "DAILY_LOSS_LIMIT", 0.05)
    b = make_bot()
    rd = MagicMock(_available=True, redis_client=FakeRedis())
    monkeypatch.setattr(Config, "PAPER_TRADING", True)
    b.risk_manager = RiskManager(10_000.0, 0.02, redis_client=rd)
    b.risk_manager.set_day_reference(10_000.0)
    b.redis.load_trading_state = MagicMock(return_value=None)
    b._reconcile_positions = AsyncMock()
    b.api.get_balance = AsyncMock(return_value={"free": {"USDT": 300.0}, "info": {}})
    b._executor._peak_balance = b._peak_balance = 10_000.0
    return b


async def test_live_uses_its_own_balance_limits_and_correlation(bot, monkeypatch):
    monkeypatch.setattr(Config, "PAPER_TRADING", False)
    await bot._handle_mode_switch()
    # 5% дневного убытка — это $15 от настоящих $300, а не $500 от виртуальных
    assert bot.risk_manager._day_start_balance == 300.0
    assert bot.portfolio_manager.current_balance == 300.0
    assert (
        bot._executor._peak_balance == 0.0
    )  # иначе «просадка 97%» и сделки вдвое меньше
    assert bot.corr_filter._max_corr == 0.7
    bot._reconcile_positions.assert_awaited_once()


async def test_back_to_paper_restores_paper_day_reference(bot, monkeypatch):
    monkeypatch.setattr(Config, "PAPER_TRADING", False)
    await bot._handle_mode_switch()
    monkeypatch.setattr(Config, "PAPER_TRADING", True)
    await bot._handle_mode_switch()
    assert bot.risk_manager._day_start_balance == 10_000.0  # сохранённая за сегодня
    assert bot.corr_filter._max_corr == 0.95
    assert bot.risk_manager._last_reset_date == datetime.now(timezone.utc).date()
