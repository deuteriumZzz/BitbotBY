"""Постраничная загрузка свечей не обрывается на неполной странице."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from bitbot.market.data_loader import DataLoader

STEP = 900_000  # 15m в мс


class _Bybit:
    """Как Bybit: на limit=200 отдаёт 199 свечей начиная с since."""

    def __init__(self, end_ms: int) -> None:
        self.end_ms = end_ms

    async def fetch_ohlcv(self, symbol, timeframe, since=0, limit=200):  # noqa: ANN001
        start = since + (-since % STEP)
        ts = [
            t for t in range(start, start + (limit - 1) * STEP, STEP) if t < self.end_ms
        ]
        return [[t, 1.0, 1.0, 1.0, 1.0, 1.0] for t in ts]


def test_loads_the_whole_range_when_pages_are_199():
    loader = DataLoader.__new__(DataLoader)
    loader.logger = __import__("logging").getLogger("t")
    end = 1000 * STEP
    loader.api = SimpleNamespace(exchange=_Bybit(end))
    df = asyncio.run(loader._fetch_batches("BTC/USDT", "15m", since_ms=0, until_ms=end))
    assert len(df) == 1000  # раньше — 199: цикл останавливался после первой страницы
