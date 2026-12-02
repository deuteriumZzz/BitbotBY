"""Бэктест по профилю: монеты и рынок профиля, окно как в торговле, без шорта на споте."""

import json
import time
from contextlib import asynccontextmanager
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from bitbot.config.runtime.active import active_profile, set_active_profile
from bitbot.config.settings import Config
from bitbot.domain.strategies.base import BaseStrategy
from bitbot.research import backtest as bt


@pytest.fixture(autouse=True)
def _keep_active_profile():
    """main() ставит профиль процесса — в тестах процесс общий, возвращаем как было."""
    before = active_profile()
    yield
    set_active_profile(before)


def _candles(n: int) -> pd.DataFrame:
    now = int(time.time() * 1000)
    close = 100 + np.sin(np.arange(n) / 5)
    return pd.DataFrame(
        {
            "timestamp": now - 900_000 * np.arange(n)[::-1],
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1e6,
            "atr": 0.5,
        }
    )


class Probe(BaseStrategy):
    name = "probe"
    action = "sell"
    seen: list = []

    def generate_signal(self, data):
        self.seen.append(len(data))
        return {"action": self.action, "confidence": 0.9}


def _run(df):
    Probe.seen = []
    return bt.run_strategy("probe", Probe(), df, 10_000, 0.02, 0.0006, 0.001, 0.6)


def test_no_shorts_on_spot():
    with patch.object(Config, "MARKET_TYPE", "spot"):
        assert _run(_candles(300)).total_trades == 0
    with patch.object(Config, "MARKET_TYPE", "linear"):
        assert _run(_candles(300)).total_trades > 0


def test_strategy_sees_no_more_candles_than_in_trading():
    with patch.object(Config, "MARKET_TYPE", "spot"):  # сделок нет — спросят на каждой
        _run(_candles(1300))
    assert max(Probe.seen) == bt._LIVE_WINDOW and len(Probe.seen) == 1250


class Loader:
    def __init__(self, sizes):
        self.sizes = sizes

    async def get_paginated_history(self, sym, tf, months):
        if self.sizes[sym] < 0:
            raise RuntimeError("нет связи")
        return _candles(self.sizes[sym])


def _market(sizes, asked):
    @asynccontextmanager
    async def fake(profile, top_n):
        asked.append((profile, top_n))
        yield Loader(sizes), list(sizes)

    return patch("bitbot.market.market_scanner.profile_market", fake)


async def test_coins_come_from_the_profile_and_young_ones_are_skipped():
    full, asked = 3 * 30 * 96, []
    sizes = {"A/USDT": full, "NEW/USDT": 500, "ERR/USDT": -1, "B/USDT": full + 999}
    with _market({**sizes, "C/USDT": full}, asked):
        data = await bt._load_profile_data("altcoin", 2, "15m", 3)
    assert list(data) == ["A/USDT", "B/USDT"] and asked == [("altcoin", 2)]
    assert len(data["B/USDT"]) <= full + 1  # лишнее из кэша отрезано


async def test_result_says_what_was_tested(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for k, v in {"BT_PROFILE": "bluechip", "BT_MONTHS": "3", "BT_TOP_N": "3"}.items():
        monkeypatch.setenv(k, v)
    only_spot = type("OnlySpot", (Probe,), {"markets": "spot"})
    reg = {"probe": Probe, "only_spot": only_spot}
    with _market({"A/USDT": 8640}, []), patch.object(bt, "STRATEGY_REGISTRY", reg):
        with patch.object(Config, "MARKET_TYPE", "linear"):
            await bt.main()
    res = json.loads((tmp_path / "data" / "backtest_results.json").read_text())
    assert (res["profile"], res["market"], res["coins"]) == ("bluechip", "linear", 1)
    assert [r["strategy"] for r in res["results"]] == ["probe"]  # спотовая не участвует
    assert res["significant"] == 0


async def test_no_coins_is_an_error_not_yesterdays_result(monkeypatch):
    monkeypatch.setenv("BT_PROFILE", "meme")
    with _market({}, []), pytest.raises(SystemExit):
        await bt.main()
