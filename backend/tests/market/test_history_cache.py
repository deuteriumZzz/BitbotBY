"""История свечей: кэш навсегда, без дыр и без полузакрытой последней свечи."""

import time
from unittest.mock import MagicMock

import pandas as pd
import pytest

from bitbot.market import data_loader as dl

STEP = 900_000


class Exchange:
    """Биржа с монетой, которая появилась `listed` свечей назад."""

    def __init__(self, listed=5000, fail_at=None, price=1.0):
        self.now = int(time.time() * 1000) // STEP * STEP
        self.first = self.now - listed * STEP
        self.calls, self.fail_at, self.price = [], fail_at, price

    def market(self, symbol):
        return {"info": {}}

    async def fetch_ohlcv(self, symbol, tf, since=None, limit=None):
        self.calls.append(since)
        if self.fail_at is not None and len(self.calls) > self.fail_at:
            raise ValueError("обрыв")
        start = -(-since // STEP) * STEP
        ts = range(start, min(start + limit * STEP, self.now + 1), STEP)
        return [[t, 1, 1, 1, self.price, 1] for t in ts if t >= self.first]


@pytest.fixture
def loader(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def make(exchange):
        x = dl.DataLoader.__new__(dl.DataLoader)
        x.api = MagicMock(exchange=exchange, market_type=lambda: "linear")
        x.logger = MagicMock()
        x.calculate_technical_indicators = lambda df: df
        return x

    return make


async def _get(loader, exchange, months=1.0):
    return await loader(exchange).get_paginated_history("A/USDT", "15m", months=months)


def _whole(df: pd.DataFrame) -> bool:
    return bool((df["timestamp"].diff().dropna() == STEP).all())


async def test_second_time_only_new_candles_are_loaded(loader):
    first = await _get(loader, Exchange())
    assert len(first) == pytest.approx(2880, abs=2) and _whole(first)
    again = Exchange(price=2.0)
    df = await _get(loader, again)
    assert len(again.calls) <= 3 and _whole(df)
    # последняя свеча сохранялась незакрытой — взята заново, прошлые не тронуты
    assert df["close"].iloc[-1] == 2.0 and df["close"].iloc[-3] == 1.0


async def test_deeper_history_is_added_to_the_cache(loader):
    await _get(loader, Exchange(), months=0.5)
    df = await _get(loader, Exchange(), months=1.5)
    assert len(df) == pytest.approx(4320, abs=3) and _whole(df)


async def test_young_coin_gives_all_it_has(loader):
    df = await _get(loader, Exchange(listed=700), months=3)
    assert len(df) == 701 and _whole(df)


async def test_broken_connection_never_leaves_a_hole(loader):
    await _get(loader, Exchange(), months=0.5)
    df = await _get(loader, Exchange(fail_at=1), months=1.5)  # оборвалось на втором
    assert _whole(df)
    healed = await _get(loader, Exchange(), months=1.5)
    assert len(healed) == pytest.approx(4320, abs=3) and _whole(healed)
