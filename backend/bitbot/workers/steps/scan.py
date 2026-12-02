"""Скан рынка (узел «Сканер»): монеты по профилю, свечи, настроение, снимки и их качество.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

from bitbot.market.market_scanner import select_symbols
from bitbot.workers.steps import sac_manage
from bitbot.workers.steps.context import CycleContext

if TYPE_CHECKING:
    from bitbot.workers.bot import TradingBot

logger = logging.getLogger("bitbot.workers.bot")


async def run(bot: "TradingBot", ctx: CycleContext) -> Optional[CycleContext]:
    bot._runtime_config.sync_active()
    bot.combiner.sac.reload_if_updated()  # модель выбранного профиля — до решений
    _profile = bot._runtime_config.get_market_profile()
    _scan_n = bot._runtime_config.get_scan_top_n()
    _excluded = bot._runtime_config.get_excluded_symbols()
    symbols, _refill_kwargs = await select_symbols(
        bot.scanner,
        _profile,
        _scan_n,
        forced=bot._runtime_config.get_forced_symbols(),
        excluded=_excluded,
    )
    # refill_kwargs: если после scan_all не хватило _scan_n монет с
    # валидными данными (молодой листинг, делистинг, сбой API) —
    # добираем следующими по рейтингу, а не смиряемся с недобором.
    try:
        bot.scanner.reset_quality()
    except Exception:  # статусы качества не должны ломать цикл
        pass
    market_data = await bot._scan_and_update_correlations(
        symbols,
        target_n=_scan_n,
        refill_kwargs=_refill_kwargs,
        excluded=_excluded,
    )
    await sac_manage.load_candles(bot, market_data)
    bot._runtime_config.set_current_symbols(_profile, list(market_data.keys()))
    try:
        await bot._sync_sentiment_poller(_profile, list(market_data.keys()))
    except Exception as e:  # соцсети не должны срывать торговый цикл
        logger.warning("Social sentiment sync failed: %s", e)
    await bot._inject_sentiment(market_data)
    snapshots = await bot._cycle.collect_snapshots(
        list(market_data.keys()), market_data
    )
    bad_data = bot._record_data_quality(snapshots)
    bot._publish_event(
        "radar.stage",
        {
            "stage": "scan",
            "symbols": [s.get("symbol") for s in snapshots],
            "bad_data": bad_data,
        },
    )
    balance = await bot._get_balance_usdt()
    return replace(
        ctx,
        profile=_profile,
        market_data=market_data,
        snapshots=snapshots,
        balance=balance,
    )
