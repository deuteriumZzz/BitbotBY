"""SAC в торговле: видит то же, что в обучении; открывает, уменьшает и закрывает сделки."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from bitbot.config.runtime import RuntimeConfig
from bitbot.config.settings import Config
from bitbot.ml import sac_signal as sg
from bitbot.ml import train_sac as ts
from bitbot.ml.sac_env import Account, make_coin
from bitbot.signals.combiner import SignalCombiner
from bitbot.workers.steps import sac_manage
from tests.infra.test_bot_bus import FakeRedis
from tests.rl.conftest import STEP, candles


@pytest.fixture
def signal(trained, monkeypatch):
    monkeypatch.setattr(sg, "sac_model_path", lambda *a: trained[0])
    s = sg.SACSignal()
    assert s.loaded
    return s


class Spy:
    """Вместо сети: запоминает, что ей показали, и отвечает заданным числом."""

    def __init__(self, answer=0.8):
        self.answer, self.seen = answer, None

    def __call__(self, obs):
        self.seen = np.asarray(obs)
        return np.array([self.answer])


def _candles(signal, monkeypatch, n=997):
    """Последняя закрытая свеча — та, на которой сеть решает; следующая ещё идёт."""
    coin, btc = (candles(1020, seed=s).iloc[: n + 1] for s in (4, 9))
    now = int(coin["timestamp"].iloc[-1]) + STEP // 2
    monkeypatch.setattr(sg.time, "time", lambda: now / 1000)
    signal.candles_provider = {"X/USDT": coin, sg.BTC: btc}.get
    return coin.iloc[:-1], btc, int(coin["timestamp"].iloc[-1])


def test_trading_shows_the_network_exactly_what_training_did(signal, monkeypatch):
    """Главная болезнь прежнего движка: в торговле сеть видела другие числа."""
    closed, btc, decided = _candles(signal, monkeypatch)
    spy = signal._model = Spy()
    table = ts.add_context(closed, btc, None).assign(funding_rate=0.0003)
    coin = make_coin("X/USDT", table)
    coin = coin.with_features(ts.normalize(coin.features, signal._meta["stats"]))

    account = Account(coin.part(len(coin) - 1, len(coin)))
    signal.target("X/USDT", 0.0003)
    np.testing.assert_allclose(spy.seen, account.observation(), atol=2e-3)

    # и свою позицию: половина шорта, вошли 10 свечей назад на 2% выше
    price = float(closed["close"].iloc[-1])
    account.exposure, account.entry, account.age = -0.5, price / 0.98, 10
    pos = {
        "side": "sell",
        "qty": 5.0,
        "sac_full_qty": 10.0,
        "entry": price / 0.98,
        "opened_at": (decided - 10 * STEP) / 1000,
    }
    signal.target("X/USDT", 0.0003, pos)
    np.testing.assert_allclose(spy.seen, account.observation(), atol=2e-3)


def test_open_trade_is_reviewed_once_per_decision(signal, monkeypatch):
    _, _, decided = _candles(signal, monkeypatch)
    signal._model = Spy(0.8)
    pos = {"side": "buy", "qty": 1.0, "sac_full_qty": 1.0, "entry": 100.0}
    fresh = {**pos, "opened_at": (decided + 1000) / 1000}
    assert signal.target("X/USDT", 0.0, fresh) is None  # открыта этим же решением
    old = {**pos, "opened_at": (decided - 8 * STEP) / 1000}
    assert signal.target("X/USDT", 0.0, old) == pytest.approx(0.8)
    assert signal.target("X/USDT", 0.0, old) is None  # на эти свечи уже ответила
    # между решениями — мнение последнего ровного часа, а не свежей свечи
    _candles(signal, monkeypatch, n=999)
    seen = signal._model = Spy(0.8)
    signal.target("X/USDT")
    first = seen.seen
    _candles(signal, monkeypatch, n=997)
    signal.target("X/USDT")
    np.testing.assert_allclose(seen.seen, first, atol=1e-6)


def test_unfinished_candle_is_not_shown():
    df = candles(100)
    last = int(df["timestamp"].iloc[-1])
    assert len(sg.closed_candles(df, last + STEP // 2)) == 99
    assert len(sg.closed_candles(df, last + STEP)) == 100


def test_no_opinion_without_candles_market_or_model(signal, monkeypatch):
    _candles(signal, monkeypatch)
    coin = signal.candles_provider("X/USDT")
    signal.candles_provider = {"X/USDT": coin}.get  # BTC нет: рынок не виден
    assert signal.target("X/USDT") is None
    assert signal.target("NOPE/USDT") is None
    assert signal.get_signal({"symbol": "X/USDT"})["action"] == "hold"
    signal.loaded = False
    assert signal.target("X/USDT") is None


def test_spot_model_never_shorts(signal, monkeypatch):
    _candles(signal, monkeypatch)
    signal._model = Spy(-0.9)
    assert signal.get_signal({"symbol": "X/USDT"})["action"] == "sell"
    signal._meta = {**signal._meta, "market": "spot"}
    assert signal.target("X/USDT") == 0.0
    assert signal.get_signal({"symbol": "X/USDT"})["action"] == "hold"


# ── размер и ведение сделки ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    "side, qty, target, keep",
    [
        ("buy", 10, 1.0, 1.0),
        ("buy", 10, 0.4, 0.4),  # уменьшить до 40%
        ("buy", 10, 0.8, 1.0),  # мелкая поправка не стоит комиссии
        ("buy", 4, 0.9, 1.0),  # «держать больше» — доливать бот не умеет
        ("buy", 8, 0.4, 0.5),  # из 80% в 40%: половину остатка
        ("buy", 4, 0.2, 0.0),  # держать крошку незачем
        ("buy", 10, 0.0, 0.0),
        ("buy", 10, -0.7, 0.0),  # развернулась — закрыть
        ("sell", 10, -0.5, 0.5),
        ("sell", 10, 0.5, 0.0),
    ],
)
def test_how_much_of_the_trade_to_keep(side, qty, target, keep):
    pos = {"side": side, "qty": qty, "sac_full_qty": 10}
    assert sg.keep_fraction(pos, target) == pytest.approx(keep)


def _bot(target, mode="dqn", tradable=True, **pos):
    monitor = SimpleNamespace(
        _force_close_at_market=AsyncMock(), close_fraction=AsyncMock()
    )
    sac = SimpleNamespace(
        loaded=True, tradable=tradable, target=MagicMock(return_value=target)
    )
    position = {"side": "buy", "qty": 10.0, "entry": 10.0, "sac_full_qty": 10.0, **pos}
    return SimpleNamespace(
        _runtime_config=SimpleNamespace(
            get_mode=lambda: mode, get_timeframe=lambda: "15m"
        ),
        combiner=SimpleNamespace(sac=sac, extra_candles={}),
        scanner=SimpleNamespace(_fetch_one=AsyncMock(side_effect=lambda s, tf: (s, 1))),
        api=SimpleNamespace(get_current_price=AsyncMock(return_value=10.0)),
        _position_monitor=monitor,
        _monitored={"X/USDT": position, "WAIT/USDT": None},
        _monitored_lock=asyncio.Lock(),
        _ledger_write=MagicMock(),
    )


async def test_network_reduces_and_closes_its_own_trades():
    bot = _bot(0.4)
    await sac_manage.run(bot, {"X/USDT": {"funding_rate": 0.0002}})
    args = bot._position_monitor.close_fraction.await_args
    assert args.args[2] == pytest.approx(0.6)
    assert bot.combiner.sac.target.call_args.args[1] == 0.0002
    bot = _bot(-0.5)
    await sac_manage.run(bot, {})
    reason = bot._position_monitor._force_close_at_market.await_args.args[5]
    assert reason.startswith("sac_exit")


async def test_tiny_rest_is_closed_completely():
    bot = _bot(0.3, qty=1.0, sac_full_qty=1.0)  # останется $3 — биржа не примет
    await sac_manage.run(bot, {})
    bot._position_monitor._force_close_at_market.assert_awaited_once()


@pytest.mark.parametrize(
    "kw", [{"mode": "local"}, {"tradable": False}, {"sac_full_qty": 0.0}]
)
async def test_foreign_trades_and_unapproved_models_are_left_alone(kw):
    bot = _bot(-1.0, **kw)
    await sac_manage.run(bot, {})
    bot._position_monitor._force_close_at_market.assert_not_awaited()
    bot._position_monitor.close_fraction.assert_not_awaited()


async def test_btc_and_held_coins_are_loaded_when_the_scan_has_no_them():
    bot = _bot(0.5)
    await sac_manage.load_candles(bot, {"ETH/USDT": 1})
    assert set(bot.combiner.extra_candles) == {"X/USDT", sg.BTC}
    watching = _bot(0.5, mode="ai", tradable=False)  # отвечает рядом с AI, не решает
    await sac_manage.load_candles(watching, {"ETH/USDT": 1})
    assert set(watching.combiner.extra_candles) == {sg.BTC}
    idle = _bot(0.5, mode="local")
    await sac_manage.load_candles(idle, {})
    assert idle.combiner.extra_candles == {}


async def test_recommendation_carries_size_stop_and_funding(monkeypatch):
    sac = MagicMock(loaded=True, tradable=True, stop=0.04)
    sac.get_signal.return_value = {"action": "sell", "confidence": 0.8, "size": 0.8}
    rc = RuntimeConfig(MagicMock(redis_client=FakeRedis()))
    rc.set_mode("dqn")
    c = SignalCombiner(MagicMock(), rc=rc, sac=sac)
    monkeypatch.setattr(c, "_min_conf", lambda: 0.6)
    monkeypatch.setattr(c, "_generate_context_signals", lambda *a: [])
    ctx = {"X/USDT": {"funding_rate": 0.0005}}
    df = candles(10)
    recs = await c.combine(
        [{"symbol": "X/USDT", "price": 100.0}],
        1000.0,
        market_data={"X/USDT": df},
        market_context=ctx,
    )
    assert recs[0]["sac_size"] == 0.8 and recs[0]["stop_loss"] == pytest.approx(104.0)
    assert recs[0]["take_profit"] == 0.0  # выходит сама сеть
    assert sac.get_signal.call_args.args[0]["market_context"] == ctx["X/USDT"]
    assert sac.candles_provider("X/USDT") is df


def test_model_needs_owner_approval(trained, signal, monkeypatch):
    from bitbot.ml.model_registry import ModelRegistry, default_registry_path

    monkeypatch.setattr(Config, "PAPER_TRADING", True)
    monkeypatch.setattr(Config, "SAC_REQUIRE_APPROVAL", True)
    assert not signal.tradable
    reg = ModelRegistry(default_registry_path(trained[0]))
    reg.register("m", trained[0])
    assert not signal.tradable  # кандидат
    reg.approve_for_paper("m", "owner")
    assert signal.tradable
    monkeypatch.setattr(Config, "PAPER_TRADING", False)
    assert not signal.tradable  # в Live допуска к Paper мало
