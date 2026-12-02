"""Кто есть кто среди монет: блючип, альткоин или мемкоин — каждая ровно в одном классе.

Класс — это то, чем монета ЯВЛЯЕТСЯ, а не как она двигалась сегодня:

* мемкоин — категория «meme» на CoinGecko или наш список. Спокойный DOGE и монета, выросшая
  втрое за сутки, — одинаково мемы;
* блючип — N крупнейших по капитализации из остальных;
* альткоин — всё прочее.

Поэтому профили не пересекаются в принципе, а от скачка цены монета в чужой профиль не
переезжает. Обороты и движение — уже пределы внутри профиля (`CoinPick`).

Справочник обновляется раз в сутки и лежит в файле: его читают и обучение, и бэктест. Нет
связи — остаётся прежний; нет файла — встроенный список крупнейших и мемов.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, FrozenSet, List, Mapping, Tuple

from bitbot.config.settings import MEME_COIN_BASES, STABLECOIN_BASES, coin_name

logger = logging.getLogger(__name__)

PATH = "data/coin_classes.json"
URL = "https://api.coingecko.com/api/v3/coins/markets"
PAGES = 4  # по 250 монет: у более мелких капитализация уже ничего не решает
PAUSE_S = 15.0  # бесплатный лимит CoinGecko — несколько запросов в минуту
BUSY_S = 70.0  # «слишком часто» (429): лимит общий с детектором сезона, ждём минуту
ATTEMPTS = 5
MAX_AGE_S = 24 * 3600.0

# Запас на случай, когда справочника ещё нет: крупнейшие по порядку.
_BIGGEST = (
    "BTC ETH BNB XRP SOL TRX HYPE ZEC XMR LINK ADA XLM BCH NEAR LTC CC UNI AVAX SUI "
    "TON HBAR TAO DOT AAVE"
).split()

# Те же BTC, ETH и SOL под другим именем: вторая ставка на ту же монету.
_WRAPPED = frozenset(
    "ETHBTC WBTC CBBTC TBTC STETH WSTETH WETH WBETH METH CMETH RETH CBETH EZETH WEETH "
    "BBSOL JITOSOL MSOL BNSOL JUPSOL".split()
)

Page = List[Dict[str, Any]]
Fetch = Callable[[Dict[str, Any]], Awaitable[Page]]


@dataclass(frozen=True)
class Classes:
    caps: Mapping[str, float] = field(
        default_factory=lambda: {s: float(-i) for i, s in enumerate(_BIGGEST)}
    )
    memes: FrozenSet[str] = MEME_COIN_BASES
    stables: FrozenSet[str] = STABLECOIN_BASES

    def is_meme(self, base: str) -> bool:
        return coin_name(base) in self.memes

    def is_skipped(self, base: str) -> bool:
        """Доллары (USDY, RLUSD…) и обёртки BTC, ETH, SOL: отдельной торговой идеи в них нет."""
        dollar = base.startswith("USD") or base.endswith("USD")
        return dollar or base in self.stables or base in _WRAPPED

    def cap(self, base: str) -> float:
        """Капитализация для порядка; неизвестная — в самом конце."""
        return self.caps.get(coin_name(base), float("-inf"))


def build(pages: Page, memes: Page, stables: Page) -> Dict[str, Any]:
    """Справочник из ответов CoinGecko; ValueError — ответ непохож на правду."""

    def sym(c: Dict[str, Any]) -> str:
        return str(c.get("symbol") or "").upper()

    owner: Dict[str, Tuple[str, float]] = {}  # тикер → самая крупная монета с ним
    for c in pages:
        cap = float(c.get("market_cap") or 0.0)
        if cap > owner.get(sym(c), ("", -1.0))[1]:
            owner[sym(c)] = (str(c.get("id")), cap)

    def named(group: Page) -> List[str]:
        # Тикеры повторяются: есть мем LINK. Верим, только если это та самая монета.
        return sorted(
            {
                sym(c)
                for c in group
                if sym(c) and owner.get(sym(c), (str(c.get("id")), 0))[0] == c.get("id")
            }
        )

    caps = {s: cap for s, (_, cap) in owner.items() if s and cap > 0}
    meme_names, stable_names = named(memes), named(stables)
    if len(caps) < 300 or len(meme_names) < 50 or "USDT" not in stable_names:
        raise ValueError("ответ CoinGecko неполный")
    if {"BTC", "ETH"} - set(caps) or {"BTC", "ETH"} & set(meme_names + stable_names):
        raise ValueError("ответ CoinGecko перепутал монеты")
    return {"caps": caps, "memes": meme_names, "stables": stable_names}


async def _get(params: Dict[str, Any]) -> Page:
    import aiohttp

    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout, trust_env=True) as session:
        async with session.get(URL, params=params) as r:
            r.raise_for_status()
            return list(await r.json())


async def refresh(
    fetch: Fetch = _get,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Скачивает справочник и заменяет файл целиком; при сбое файл остаётся прежним."""
    base = {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250}
    asks: List[Dict[str, Any]] = [{**base, "page": p + 1} for p in range(PAGES)]
    asks += [{**base, "page": p + 1, "category": "meme-token"} for p in range(2)]
    asks += [{**base, "page": 1, "category": "stablecoins"}]
    got: List[Page] = []
    for params in asks:
        for attempt in range(1, ATTEMPTS + 1):
            try:
                got.append(await fetch(params))
                break
            except Exception as exc:
                if attempt == ATTEMPTS:
                    raise
                logger.info("Справочник монет: повтор через минуту (%s)", exc)
                await sleep(BUSY_S)
        await sleep(PAUSE_S)
    data = build(
        [c for page in got[:PAGES] for c in page], got[PAGES] + got[PAGES + 1], got[-1]
    )
    os.makedirs(os.path.dirname(os.path.abspath(PATH)), exist_ok=True)
    with open(PATH + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(PATH + ".tmp", PATH)
    logger.info(
        "Справочник монет обновлён: %d с капитализацией, мемов %d",
        len(data["caps"]),
        len(data["memes"]),
    )


def stale() -> bool:
    try:
        return time.time() - os.path.getmtime(PATH) > MAX_AGE_S
    except OSError:
        return True


_cache: Tuple[float, Classes] = (-1.0, Classes())


def load() -> Classes:
    """Справочник из файла (перечитывается, когда файл сменился)."""
    global _cache
    try:
        at = os.path.getmtime(PATH)
        if at != _cache[0]:
            with open(PATH, encoding="utf-8") as f:
                d = json.load(f)
            _cache = (
                at,
                Classes(
                    {str(k): float(v) for k, v in d["caps"].items()},
                    frozenset(d["memes"]) | MEME_COIN_BASES,
                    frozenset(d["stables"]) | STABLECOIN_BASES,
                ),
            )
        return _cache[1]
    except FileNotFoundError:
        return Classes()
    except (OSError, ValueError, KeyError, AttributeError) as exc:
        logger.warning("Справочник монет не прочитан (%s) — встроенный список", exc)
        return Classes()
