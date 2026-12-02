"""Нейросеть ведёт сделки, которые сама открыла: уменьшает или закрывает.

Работает в режимах «Нейросеть» и «AI + нейросеть», пока модель допущена. Чужие сделки (стратегии,
AI без нейросети, доверенные каналы) не трогает. Стоп-лосс остаётся страховкой.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Dict, Mapping

from bitbot.domain.trading_modes import uses_sac
from bitbot.domain.types import is_sac_trade
from bitbot.ml.sac_signal import BTC, keep_fraction

if TYPE_CHECKING:
    from bitbot.workers.bot import TradingBot

logger = logging.getLogger("bitbot.workers.bot")

MIN_REST_USDT = 6.0  # меньший остаток биржа не даст закрыть отдельным ордером


def active(bot: "TradingBot") -> bool:
    return bool(
        uses_sac(bot._runtime_config.get_mode())
        and getattr(bot.combiner.sac, "tradable", False)
    )


async def load_candles(bot: "TradingBot", market_data: Mapping[str, Any]) -> None:
    """Свечи BTC и открытых монет, которых нет в скане: без них сеть не может судить.

    BTC нужен и там, где SAC не решает: она отвечает рядом с AI на те же вопросы."""
    extra: Dict[str, Any] = {}
    need = {BTC} if getattr(bot.combiner.sac, "loaded", False) else set()
    if active(bot):
        need |= {s for s, p in bot._monitored.items() if p is not None}
    if need and bot._runtime_config.get_mode() != "local":
        timeframe = bot._runtime_config.get_timeframe()
        for sym in need - set(market_data):
            found = await bot.scanner._fetch_one(sym, timeframe)
            if found is not None:
                extra[sym] = found[1]
    bot.combiner.extra_candles = extra


async def run(bot: "TradingBot", context: Mapping[str, Any]) -> None:
    if not active(bot):
        return
    monitor, lock = bot._position_monitor, bot._monitored_lock
    async with lock:
        held = {s: p for s, p in bot._monitored.items() if p and is_sac_trade(p)}
    for sym, pos in held.items():
        try:
            funding = float((context.get(sym) or {}).get("funding_rate") or 0.0)
            target = bot.combiner.sac.target(sym, funding, pos)
            if target is None:
                continue
            keep = keep_fraction(pos, target)
            if keep >= 1.0:
                continue
            price = await bot.api.get_current_price(sym)
            if not price:
                continue
            if pos["qty"] * keep * price < MIN_REST_USDT:
                keep = 0.0
            logger.info(
                "SAC ведёт %s: цель %+.2f, оставить %.0f%%", sym, target, keep * 100
            )
            bot._ledger_write("sac_manage", symbol=sym, target=target, keep=keep)
            if keep == 0.0:
                await monitor._force_close_at_market(
                    sym,
                    pos,
                    price,
                    bot._monitored,
                    lock,
                    f"sac_exit target={target:+.2f}",
                )
            else:
                await monitor.close_fraction(
                    sym, pos, 1.0 - keep, bot._monitored, lock, label="sac", price=price
                )
        except Exception as exc:  # одна монета не должна срывать цикл
            logger.error("SAC: сделку %s вести не удалось: %s", sym, exc, exc_info=True)
