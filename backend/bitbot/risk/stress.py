"""Стресс портфеля: сколько счёт потеряет, если BTC резко упадёт или вырастет на 20%.

В обвал монеты ходят вместе, поэтому бета каждой — не меньше 1 (и не больше 3: на окне в
50 свечей бывает шум). Считаются обе стороны: набор шортов теряет на резком росте.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional

from numpy.typing import NDArray

from bitbot.risk.advanced import StressPosition, stress_btc_shock
from bitbot.risk.shadow import asset_risk

SHOCK = 0.20
BETA_MIN, BETA_MAX = 1.0, 3.0


def margin(positions: Mapping[str, Mapping[str, Any]]) -> float:
    """Залог открытых позиций: вместе со свободным балансом это капитал."""
    return sum(
        float(p.get("qty") or 0)
        * float(p.get("entry") or 0)
        / max(float(p.get("lev") or 1.0), 1.0)
        for p in positions.values()
    )


def portfolio_stress(
    positions: Mapping[str, Mapping[str, Any]],
    equity: float,
    returns: Callable[[str], Optional[NDArray[Any]]],
) -> Dict[str, Any]:
    """{down, up} — результат при BTC −20% и +20%; loss_pct — худший из двух, доля капитала."""
    held = []
    for sym, p in positions.items():
        sign = 1.0 if p.get("side", "buy") in ("buy", "long") else -1.0
        beta = min(max(asset_risk(sym, returns)["beta"], BETA_MIN), BETA_MAX)
        notional = sign * float(p.get("qty") or 0) * float(p.get("entry") or 0)
        held.append(StressPosition(sym, notional, beta))
    if not held or equity <= 0:
        return {"down": 0.0, "up": 0.0, "loss_pct": 0.0, "n": len(held)}
    down = stress_btc_shock(held, equity, -SHOCK)["pnl"]
    up = stress_btc_shock(held, equity, SHOCK)["pnl"]
    return {
        "down": round(down, 2),
        "up": round(up, 2),
        "loss_pct": round(max(0.0, -min(down, up)) / equity, 4),
        "n": len(held),
    }
