"""Отбор монет: у каждого профиля свой, действует в торговле, обучении и показе до сохранения."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from bitbot.config.runtime import RuntimeConfig, active
from bitbot.config.runtime.presets import CoinPick, default_pick
from bitbot.execution.order_executor import OrderExecutor
from bitbot.market.market_scanner import MarketScanner, ProfileView, select_symbols
from bitbot.workers.commands import BotCommands
from bitbot.workers.steps import scan
from tests.core.test_reconciliation import make_bot
from tests.dashboard.test_dashboard_control import StrRedis


def ticker(volume, range_pct):
    return {"quoteVolume": volume, "low": 100.0, "high": 100.0 + range_pct}


TICKERS = {
    "BTC/USDT": ticker(4e9, 3),
    "ETH/USDT": ticker(1e9, 3),
    "WILD/USDT": ticker(5e8, 70),
    "SOL/USDT": ticker(3e8, 4),
    "LINK/USDT": ticker(2e7, 5),
    "CALM/USDT": ticker(1e7, 1),
    "DOGE/USDT": ticker(6e7, 4),
}


def scanner(rc):
    ex = SimpleNamespace(fetch_tickers=AsyncMock(return_value=TICKERS))
    return MarketScanner(SimpleNamespace(exchange=ex), None, rc=rc)


@pytest.fixture
def rc():
    config = RuntimeConfig(MagicMock(redis_client=StrRedis()))
    config.apply_market_profile("bluechip")
    yield config
    active.set_coin_picks({})


async def coins(rc, profile, n=3, **kw):
    symbols, _ = await select_symbols(scanner(rc), profile, n, **kw)
    return [s.split("/")[0] for s in symbols]


async def test_profiles_never_share_a_coin(rc):
    rc.set_coin_pick("bluechip", {"n": 3})
    board = await scanner(rc).board()
    names = [c.symbol for coins in board.values() for c in coins]
    assert sorted(names) == sorted(TICKERS) and len(set(names)) == len(names)
    assert {c.symbol for c in board["bluechip"]} == {"BTC/USDT", "ETH/USDT", "SOL/USDT"}
    assert [c.symbol for c in board["meme"]] == ["DOGE/USDT"]


async def test_a_jump_does_not_move_a_coin_to_another_profile(rc, monkeypatch):
    """Класс — что за монета, а не как ходила: вчерашний блючип в альткоины не попадает."""
    rc.set_coin_pick("bluechip", {"n": 3})
    wild = {**TICKERS, "SOL/USDT": ticker(9e9, 40), "DOGE/USDT": ticker(9e9, 150)}
    monkeypatch.setitem(globals(), "TICKERS", wild)
    assert await coins(rc, "bluechip") == ["BTC", "ETH"]  # SOL сегодня пропускаем
    assert "SOL" not in await coins(rc, "altcoin", 50)
    assert await coins(rc, "meme") == []  # памп уже случился
    rc.set_coin_pick("meme", {"max_range": 0})
    assert await coins(rc, "meme") == ["DOGE"]


async def test_limits_work_inside_the_profile(rc):
    rc.set_coin_pick("bluechip", {"n": 3})
    assert await coins(rc, "altcoin") == ["LINK", "CALM"]  # WILD ходит на 70%
    rc.set_coin_pick("altcoin", {"max_range": 0, "min_range": 2})
    assert await coins(rc, "altcoin") == ["WILD", "LINK"]


def test_each_profile_keeps_its_own_pick(rc):
    rc.set_scan_top_n(35)  # «Все параметры» правят торгующий профиль
    rc.apply_market_profile("altcoin")
    assert rc.get_scan_top_n() == 100
    rc.apply_market_profile("bluechip")
    assert rc.get_scan_top_n() == 35  # раньше смена профиля сбрасывала
    assert rc.reset_coin_pick("bluechip") == default_pick("bluechip")


@pytest.mark.parametrize(
    "bad",
    [
        {"n": 0},
        {"n": 201},
        {"n": 2.5},
        {"min_volume": -1},
        {"min_volume": float("nan")},
        {"min_volume": "много"},
        {"max_range": True},
        {"min_range": 20, "max_range": 10},
        {"min_volume": 5, "max_volume": 5},
        {"unknown": 1},
    ],
)
def test_bad_numbers_are_refused_and_nothing_changes(rc, bad):
    with pytest.raises(ValueError):
        rc.set_coin_pick("bluechip", bad)
    assert rc.get_coin_pick("bluechip") == default_pick("bluechip")


def test_coin_without_day_range_is_skipped_only_when_the_limit_is_set():
    assert CoinPick(5).fits(1e6, 0.0)
    assert not CoinPick(5, max_range=10).fits(1e6, 0.0)


async def test_training_process_gets_the_same_pick(rc, monkeypatch):
    rc.set_coin_pick("bluechip", {"n": 3, "max_range": 2})
    rc.sync_active()
    sent = active.child_env()["COIN_PICKS"]
    assert json.loads(sent)["bluechip"]["max_range"] == 2

    active.set_coin_picks({})  # другой процесс: памяти бота нет, только окружение
    monkeypatch.setenv("COIN_PICKS", sent)
    assert await coins(ProfileView("bluechip"), "bluechip") == []
    assert await coins(ProfileView("altcoin"), "altcoin") == ["LINK", "CALM"]
    monkeypatch.setenv("COIN_PICKS", "не json")
    assert active.coin_pick("bluechip") == default_pick("bluechip")


# ── списки «Всегда сканировать» и «Исключить» ─────────────────────────────────


async def test_forced_and_excluded_lists_reach_the_scan(rc):
    rc.add_forced_symbol("CALM/USDT")
    rc.add_excluded_symbol("ETH/USDT")
    bot = make_bot()
    bot._runtime_config = rc
    bot.scanner = scanner(rc)
    rc.set_coin_pick("bluechip", {"n": 2})
    df = pd.DataFrame({"close": [1.0] * 60})
    bot.scanner.scan_all = AsyncMock(side_effect=lambda syms, tf: {s: df for s in syms})
    symbols, refill = await select_symbols(
        bot.scanner,
        "bluechip",
        2,
        forced=rc.get_forced_symbols(),
        excluded=rc.get_excluded_symbols(),
    )
    data = await bot._scan_and_update_correlations(
        symbols, target_n=2, refill_kwargs=refill, excluded=rc.get_excluded_symbols()
    )
    # своя монета не вылетает при обрезке до двух, исключённой нет
    assert list(data) == ["CALM/USDT", "BTC/USDT"]


async def test_refill_does_not_bring_excluded_back(rc):
    bot = make_bot()
    bot._runtime_config = rc
    bot.scanner = scanner(rc)
    bot.scanner.scan_all = AsyncMock(return_value={})
    await bot._scan_and_update_correlations(
        ["BTC/USDT"], target_n=3, refill_kwargs={}, excluded={"ETH/USDT"}
    )
    asked = {s for c in bot.scanner.scan_all.await_args_list[1:] for s in c.args[0]}
    assert asked and "ETH/USDT" not in asked


async def test_scan_step_passes_the_lists(rc):
    """Списки сохранялись в приложении, но торговый цикл их не читал."""
    rc.add_forced_symbol("CALM/USDT")
    rc.add_excluded_symbol("ETH/USDT")

    class Stop(Exception):
        pass

    bot = MagicMock(_runtime_config=rc, scanner=scanner(rc))
    bot._scan_and_update_correlations = AsyncMock(side_effect=Stop)
    with pytest.raises(Stop):
        await scan.run(bot, None)
    call = bot._scan_and_update_correlations.await_args
    assert call.args[0][0] == "CALM/USDT" and "ETH/USDT" not in call.args[0]
    assert call.kwargs["excluded"] == {"ETH/USDT"}


def test_executor_never_enters_an_excluded_coin():
    ex = OrderExecutor.__new__(OrderExecutor)
    ex._runtime_config = SimpleNamespace(get_excluded_symbols=lambda: {"ETH/USDT"})
    assert ex._is_excluded("ETH/USDT") and not ex._is_excluded("BTC/USDT")
    ex._runtime_config = None
    assert not ex._is_excluded("ETH/USDT")


# ── показать до сохранения ────────────────────────────────────────────────────


async def test_preview_shows_the_result_and_changes_nothing(rc):
    rc.add_excluded_symbol("ETH/USDT")
    cmd = BotCommands.__new__(BotCommands)
    cmd._bot = SimpleNamespace(_runtime_config=rc, scanner=scanner(rc))
    got = await cmd.coins_preview({"profile": "altcoin", "pick": {"n": 1}})
    # блючипов сохранено 20: в этом маленьком рынке все немемы — блючипы
    assert got["classes"] == {"bluechip": 6, "altcoin": 0, "meme": 1}
    got = await cmd.coins_preview({"profile": "bluechip", "pick": {"n": 4}})
    assert [c["symbol"] for c in got["coins"]] == ["BTC/USDT", "SOL/USDT", "LINK/USDT"]
    assert got["classes"] == {"bluechip": 4, "altcoin": 2, "meme": 1}
    got = await cmd.coins_preview({"profile": "bluechip", "pick": {"n": 6}})
    assert [c["symbol"] for c in got["out"]] == ["WILD/USDT"] and got["out_n"] == 1
    assert rc.get_coin_pick("bluechip") == default_pick("bluechip")
    assert "bad_profile" in json.dumps(await cmd.coins_preview({"profile": "x"}))
    bad = await cmd.coins_preview({"profile": "bluechip", "pick": {"n": 0}})
    assert "от 1 до 200" in json.dumps(bad, ensure_ascii=False)
