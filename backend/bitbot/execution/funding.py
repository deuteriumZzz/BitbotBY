"""Funding в PnL сделки: оценка для paper и выплаты с биржи для live.

Эффект на PnL: минус — заплатили, плюс — получили.

Выключатель — `FUNDING_IN_PNL`: в paper по умолчанию включён, в live выключен.

* paper: настоящие ставки биржи за срок сделки (`paper_effect`).
* live: сумма выплат из `fetch_funding_history`. ccxt/Bybit отдают `amount = execFee`
  (комиссионная семантика: положительное — уплачено, отрицательное — получено), поэтому
  эффект на PnL = −Σ amount. ЗНАК НЕ ПРОВЕРЕН НА РЕАЛЬНОЙ БИРЖЕ — проверить на testnet до
  включения флага. Защита: эффект, превышающий `MAX_SHARE_OF_MARGIN` маржи, считается
  аномалией и не применяется.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, Iterable, Optional

logger = logging.getLogger(__name__)

PAPER_TIMEOUT_S = 5.0  # закрытие сделки не ждёт биржу дольше
MAX_SHARE_OF_MARGIN = 0.5  # предложение: funding > 50% маржи за сделку — аномалия


async def paper_effect(
    api: Any,
    symbol: str,
    side: str,
    qty: float,
    entry: float,
    exit_price: float,
    opened_at: float,
) -> Optional[float]:
    """Что заплатила бы настоящая сделка: ставки биржи, списанные за срок удержания.

    Лонг платит при положительной ставке, шорт получает. Сделка, закрытая до списания, не
    платит ничего. None — спот или биржа не ответила.
    """
    try:
        market = api.exchange.market(symbol)  # на фьючерсах 'BTC/USDT' — это контракт
        if not market.get("contract"):
            return None  # у спота платы за удержание нет
        rows = await asyncio.wait_for(
            api.exchange.fetch_funding_rate_history(
                market["symbol"], int(opened_at * 1000), 200
            ),
            PAPER_TIMEOUT_S,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 — не должно ломать закрытие
        logger.warning("funding rates for %s unavailable: %s", symbol, exc)
        return None
    rate = sum(
        float(x["fundingRate"])
        for x in rows or []
        if float(x["timestamp"]) > opened_at * 1000
    )
    sign = 1.0 if side in ("buy", "long") else -1.0
    return -sign * qty * (entry + exit_price) / 2.0 * rate


def effect_from_history(entries: Iterable[Dict[str, Any]]) -> float:
    """Эффект на PnL по записям `fetch_funding_history` (amount > 0 — уплачено)."""
    total = 0.0
    for e in entries:
        try:
            total += float(e.get("amount") or 0.0)
        except (TypeError, ValueError):
            continue
    return -total


def is_sane(effect: float, margin: float) -> bool:
    return margin <= 0 or abs(effect) <= MAX_SHARE_OF_MARGIN * margin


async def live_effect(
    api: Any, symbol: str, since_ms: int, limit: int = 100
) -> Optional[float]:
    """Выплаты funding по символу с момента открытия; None — биржа не ответила."""
    try:
        entries = await api.exchange.fetch_funding_history(
            symbol, since=since_ms, limit=limit
        )
    except asyncio.CancelledError:
        raise
    except (
        Exception
    ) as exc:  # noqa: BLE001 — отсутствие данных не должно ломать закрытие
        logger.warning("funding history for %s unavailable: %s", symbol, exc)
        return None
    return effect_from_history(entries or [])
