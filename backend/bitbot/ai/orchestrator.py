"""Оркестратор AI: решает, о каких монетах вообще стоит спрашивать языковую модель.

Без него AI получает все отобранные монеты каждый цикл, даже когда на рынке ничего не
происходит. С ним стратегии (они бесплатные) смотрят первыми, и к AI уходят только монеты, где:

* несколько РАЗНЫХ подходов (тренд, возврат к среднему, объём…) видят одну сторону, а против
  почти никого — десять индикаторов тренда считаются за один голос;
* вопрос новый: сторона сменилась или с прошлого ответа прошло `REASK_S`.

Нет таких монет — запроса в этом цикле нет. Сам оркестратор сделок не открывает и ответ AI не
меняет: монета, о которой не спросили, просто остаётся без входа.
"""

from __future__ import annotations

from typing import Any, Collection, Dict, List, Mapping, Optional, Tuple

import pandas as pd

from bitbot.domain.signal_intelligence import strategy_family
from bitbot.domain.strategies import STRATEGY_REGISTRY, create_strategy

MIN_FOR = 3  # разных подходов за одну сторону
MAX_AGAINST = 1  # разных подходов против
REASK_S = 3600.0  # о той же стороне той же монеты — не чаще раза в час


def side_of(df: pd.DataFrame, kind: str, disabled: Collection[str] = ()) -> str:
    """В какую сторону смотрят включённые стратегии: buy, sell или '' — согласия нет."""
    votes: Dict[str, set[str]] = {"buy": set(), "sell": set()}
    for name, cls in STRATEGY_REGISTRY.items():
        if name in disabled or getattr(cls, "markets", "both") not in ("both", kind):
            continue
        try:
            action = create_strategy(name).generate_signal(df).get("action")
        except Exception:  # упавшая стратегия не голосует
            continue
        if action in votes:
            votes[action].add(strategy_family(name))
    side, other = ("buy", "sell")
    if len(votes["sell"]) > len(votes["buy"]):
        side, other = other, side
    if side == "sell" and kind == "spot":
        return ""  # на споте продавать нечего
    ok = len(votes[side]) >= MIN_FOR and len(votes[other]) <= MAX_AGAINST
    return side if ok else ""


class Orchestrator:
    def __init__(self) -> None:
        self._asked: Dict[str, Tuple[str, float]] = {}  # монета → (сторона, когда)

    def pick(
        self,
        snapshots: List[Dict[str, Any]],
        market_data: Mapping[str, Optional[pd.DataFrame]],
        kind: str,
        disabled: Collection[str],
        now: float,
    ) -> List[Dict[str, Any]]:
        """Снимки монет, о которых стоит спросить AI сейчас."""
        out = []
        for snap in snapshots:
            sym = snap["symbol"]
            df = market_data.get(sym)
            if df is None or df.empty:
                continue
            side = side_of(df, kind, disabled)
            if not side:
                self._asked.pop(sym, None)  # согласие пропало: новое — новый вопрос
                continue
            last_side, at = self._asked.get(sym, ("", 0.0))
            if side == last_side and now - at < REASK_S:
                continue
            self._asked[sym] = (side, now)
            out.append(snap)
        return out

    def forget(self, snapshots: List[Dict[str, Any]]) -> None:
        """AI не ответил: вопрос остаётся незаданным."""
        for snap in snapshots:
            self._asked.pop(snap["symbol"], None)
