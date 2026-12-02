"""Справочник монет: мем, стейбл, капитализация — из CoinGecko, с запасом на случай сбоя."""

import pytest

from bitbot.market import coin_classes as cc


def page(names, start=1e12):
    return [
        {"id": n.lower(), "symbol": n.lower(), "market_cap": start / (i + 1)}
        for i, n in enumerate(names)
    ]


ALL = ["BTC", "ETH", "USDT", "BNB", "DOGE", "LINK"] + [f"C{i}" for i in range(400)]
MEMES = page(["DOGE"] + [f"C{i}" for i in range(300, 380)])
STABLES = page(["USDT", "RLUSD"])


def test_build_and_reading():
    fake = {"id": "link-the-dog", "symbol": "link", "market_cap": 1e5}
    got = cc.build(page(ALL), MEMES + [fake], STABLES)
    assert "DOGE" in got["memes"] and "RLUSD" in got["stables"]
    assert "LINK" not in got["memes"]  # мем с чужим тикером не превращает LINK в мем
    assert got["caps"]["BTC"] > got["caps"]["ETH"]


@pytest.mark.parametrize(
    "pages, memes, stables",
    [
        (page(["BTC", "ETH"]), MEMES, STABLES),
        (page(ALL), page(["DOGE"]), STABLES),
        (page(ALL), MEMES + page(["BTC"]), STABLES),
        (page(ALL), MEMES, []),
    ],
)
def test_strange_answers_are_refused(pages, memes, stables):
    with pytest.raises(ValueError):
        cc.build(pages, memes, stables)


async def test_refresh_replaces_the_file_only_on_success():
    asked = []

    async def fetch(params):
        if params["page"] == 2 and not waits.count(cc.BUSY_S):
            raise RuntimeError("429")  # «слишком часто»: повторяем эту же страницу
        asked.append(params)
        if params.get("category") == "meme-token":
            return MEMES if params["page"] == 1 else []
        if params.get("category") == "stablecoins":
            return STABLES
        return page(ALL) if params["page"] == 1 else []

    waits = []

    async def no_sleep(s):
        waits.append(s)

    assert cc.stale() and cc.load().is_meme("1000PEPE")  # файла нет: встроенный список
    await cc.refresh(fetch, no_sleep)
    now = cc.load()
    assert not cc.stale() and len(asked) == cc.PAGES + 3
    assert waits.count(cc.BUSY_S) == 1
    assert now.is_meme("C350") and now.is_meme("1000PEPE") and "RLUSD" in now.stables
    assert now.cap("BTC") > now.cap("C10") > now.cap("UNKNOWN")

    async def broken(params):
        return []

    with pytest.raises(ValueError):
        await cc.refresh(broken, no_sleep)
    assert cc.load().is_meme("C350")  # прежний справочник цел


def test_broken_file_falls_back_to_the_builtin_list():
    with open(cc.PATH, "w", encoding="utf-8") as f:
        f.write("{не json")
    assert cc.load().is_meme("DOGE") and cc.load().cap("BTC") > cc.load().cap("AAVE")


def test_dollars_and_wrapped_coins_belong_to_nobody():
    c = cc.load()
    for base in ("USDT", "USDY", "RLUSD", "STETH", "BBSOL", "WBTC"):
        assert c.is_skipped(base), base
    for base in ("BTC", "ETH", "SOL", "SUI", "SUSHI"):
        assert not c.is_skipped(base), base
