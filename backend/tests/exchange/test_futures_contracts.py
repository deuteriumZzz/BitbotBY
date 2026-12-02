"""На фьючерсах 'BTC/USDT' — бессрочный контракт, а не спот (настоящий ccxt, без сети)."""

from __future__ import annotations

from types import SimpleNamespace

import ccxt.async_support as ccxt
import pytest

from bitbot.adapters.exchange.bybit import BybitAPI
from bitbot.config.settings import coin_name
from bitbot.market.data_loader import DataLoader
from bitbot.market.market_scanner import MarketScanner, ProfileView


def _market(base: str, kind: str, step: float) -> dict:
    swap = kind == "swap"
    return {
        "id": f"{base}USDT",
        "symbol": f"{base}/USDT" + (":USDT" if swap else ""),
        "base": base,
        "quote": "USDT",
        "settle": "USDT" if swap else None,
        "type": kind,
        "spot": not swap,
        "swap": swap,
        "future": False,
        "option": False,
        "contract": swap,
        "linear": swap,
        "inverse": False,
        "contractSize": 1 if swap else None,
        "active": True,
        "precision": {"amount": step, "price": 0.01},
        "limits": {"amount": {"min": step}, "cost": {}, "price": {}, "leverage": {}},
        "info": {},
    }


@pytest.fixture
def api():
    def make(market_type: str) -> BybitAPI:
        rc = SimpleNamespace(get_market_type=lambda: market_type)
        a = BybitAPI(runtime_config=rc)
        a.exchange = ccxt.bybit({"options": {"defaultType": market_type}})
        a.exchange.set_markets(
            [
                _market("BTC", "spot", 0.00001),
                _market("BTC", "swap", 0.001),
                _market("1000PEPE", "swap", 100),
                _market("ONLYSPOT", "spot", 1),
            ]
        )
        a._use_contracts()
        return a

    return make


def test_futures_orders_and_prices_go_to_the_contract(api):
    a = api("linear")
    assert a.exchange.market("BTC/USDT")["type"] == "swap"
    req = a.exchange.create_order_request("BTC/USDT", "market", "sell", 0.01)
    assert req["category"] == "linear"  # раньше — spot: в Live шорт стал бы продажей
    assert a.round_quantity("BTC/USDT", 0.0127) == 0.012  # шаг контракта, не спота
    assert a.exchange.market("1000PEPE/USDT")["symbol"] == "1000PEPE/USDT:USDT"
    with pytest.raises(ccxt.BadSymbol):  # спот вместо контракта не подставляем
        a.exchange.market("ONLYSPOT/USDT")


def test_spot_mode_stays_on_spot(api):
    a = api("spot")
    assert a.exchange.market("BTC/USDT")["type"] == "spot"
    req = a.exchange.create_order_request("BTC/USDT", "limit", "buy", 0.01, 100.0)
    assert req["category"] == "spot"


def test_switching_the_market_on_the_fly(api):
    a = api("linear")
    a._runtime_config.get_market_type = lambda: "spot"
    a.sync_market_type()
    assert a.exchange.market("BTC/USDT")["type"] == "spot"


def test_spot_and_contract_history_do_not_share_a_file():
    spot = DataLoader._csv_cache_path("BTC/USDT", "15m", "spot")
    perp = DataLoader._csv_cache_path("BTC/USDT", "15m", "linear")
    assert spot.endswith("BTC_USDT_15m.csv") and spot != perp


def test_coin_name_ignores_the_pack_size():
    names = ["1000PEPE", "SHIB1000", "1000000MOG", "PEPE", "1INCH", "BTC"]
    assert [coin_name(n) for n in names] == [
        "PEPE",
        "SHIB",
        "MOG",
        "PEPE",
        "1INCH",
        "BTC",
    ]


async def test_coin_ranking(monkeypatch):
    tickers = {
        "BTC/USDT:USDT": 5e9,
        "BTC/USDT:USDT-261225": 1.0,  # срочный: раньше затирал оборот бессрочного
        "SOL/USDT:USDT": 3e8,
        "NVDA/USDT:USDT": 2e9,
        "XAG/USDT:USDT": 2e9,
        "1000PEPE/USDT:USDT": 6e7,
        "SHIB1000/USDT:USDT": 2e7,
        "1000LUNC/USDT:USDT": 9e7,
    }

    async def fetch_tickers(params=None):
        day = {"low": 1.0, "high": 1.05}
        return {k: {"quoteVolume": v, **day} for k, v in tickers.items()}

    markets = {
        "NVDA/USDT:USDT": {"info": {"symbolType": "stock"}},
        "XAG/USDT:USDT": {"info": {"symbolType": "commodity"}},
    }
    ex = SimpleNamespace(fetch_tickers=fetch_tickers, markets=markets)

    async def top(profile: str) -> list:
        sc = MarketScanner(SimpleNamespace(exchange=ex), None, rc=ProfileView(profile))
        return await sc.get_top_symbols(10)

    assert await top("bluechip") == ["BTC/USDT", "SOL/USDT"]
    assert await top("meme") == ["1000PEPE/USDT", "SHIB1000/USDT"]
