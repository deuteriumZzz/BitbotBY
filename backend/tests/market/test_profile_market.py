"""Обрыв связи при загрузке рынков не роняет обучение и бэктест."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from bitbot.market import market_scanner as ms


@pytest.fixture
def clients(monkeypatch):
    made = []

    def make(fail):
        def build():
            c = MagicMock(close=AsyncMock())
            c.initialize = AsyncMock(side_effect=fail.pop(0) if fail else None)
            made.append(c)
            return c

        monkeypatch.setattr(ms, "BybitAPI", build)
        monkeypatch.setattr(
            ms,
            "DataLoader",
            lambda: MagicMock(initialize=AsyncMock(), close=AsyncMock()),
        )
        monkeypatch.setattr(ms.asyncio, "sleep", AsyncMock())
        monkeypatch.setattr(ms, "MarketScanner", MagicMock())
        monkeypatch.setattr(
            ms, "select_symbols", AsyncMock(return_value=(["BTC/USDT"], {}))
        )
        return made

    return make


async def test_one_timeout_is_retried_and_every_client_is_closed(clients):
    made = clients([TimeoutError("bybit")])
    async with ms.profile_market("bluechip", 5) as (_, symbols):
        assert symbols == ["BTC/USDT"]
    assert len(made) == 2
    for c in made:
        c.close.assert_awaited()


async def test_dead_exchange_is_an_error(clients):
    made = clients([TimeoutError()] * ms.ATTEMPTS)
    with pytest.raises(TimeoutError):
        async with ms.profile_market("bluechip", 5):
            pass
    assert len(made) == ms.ATTEMPTS
