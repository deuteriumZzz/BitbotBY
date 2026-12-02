"""Лучше ли прогнозист (Chronos или TimesFM), чем догадка «цена не изменится».

Берёт монеты и таймфрейм активного профиля, много точек в прошлом, и в каждой сравнивает
прогноз на 4 свечи вперёд с тем, что было. Первая строка вывода — вывод одной фразой.

Запуск: python -m bitbot.research.forecast_report  (FORECASTER=chronos|timesfm)
"""

from __future__ import annotations

import asyncio
import os
from typing import Any, Callable, Dict, List

import numpy as np

from bitbot.ai.reliability.forecast_eval import Forecaster, evaluate, naive
from bitbot.config.runtime.presets import _MARKET_PROFILES

HORIZON = 4
CONTEXT = 256
ORIGINS = 25  # на монету; Chronos на ноутбуке считает точку около 3 секунд
COINS = 3


def chronos_forecaster() -> Forecaster:
    import torch

    from bitbot.ai.forecast import chronos

    if not chronos.is_available():
        raise SystemExit("Модель Chronos не загрузилась")
    pipe: Any = chronos._pipeline

    def f(history: np.ndarray, h: int) -> Dict[str, np.ndarray]:
        x = torch.tensor(np.asarray(history[-CONTEXT:], dtype=np.float32)).unsqueeze(0)
        q, _ = pipe.predict_quantiles(
            x, prediction_length=h, quantile_levels=[0.05, 0.5, 0.95]
        )
        v = q[0].numpy()
        return {"lo": v[:, 0], "median": v[:, 1], "hi": v[:, 2]}

    return f


def timesfm_forecaster() -> Forecaster:
    from bitbot.ai.forecast.timesfm_client import TimesFMWorker

    worker = TimesFMWorker()

    def f(history: np.ndarray, h: int) -> Dict[str, np.ndarray]:
        out = worker.forecast(history[-CONTEXT:].tolist(), h)
        if out is None:
            raise SystemExit("TimesFM не ответил")
        return {
            k: np.asarray(out[k], float) for k in ("median", "lo", "hi") if k in out
        }

    return f


MODELS: Dict[str, Callable[[], Forecaster]] = {
    "chronos": chronos_forecaster,
    "timesfm": timesfm_forecaster,
}


def report(name: str, model: Forecaster, closes: Dict[str, np.ndarray]) -> str:
    """Текст отчёта: вывод одной строкой, затем цифры по монетам."""
    rows: List[str] = []
    ratios, hits, points = [], [], 0
    for coin, y in closes.items():
        start = min(CONTEXT, len(y) // 2)
        origins = np.linspace(start, len(y) - HORIZON, ORIGINS).astype(int)
        r = evaluate({"naive": naive, name: model}, y, origins.tolist(), HORIZON)
        ratio = r[name]["mae"] / r["naive"]["mae"]
        hit = r[name]["directional_accuracy"]
        ratios.append(ratio)
        hits.append(hit)
        points += len(origins)
        rows.append(
            f"{coin:<14} ошибка к «цена не изменится»: {ratio - 1:+.0%}   "
            f"направление угадано: {hit:.0%}"
        )
    ratio, hit = float(np.mean(ratios)), float(np.mean(hits))
    # Прогнозы на соседние свечи зависимы: независимых наблюдений столько, сколько точек.
    luck = 0.5 + 2 * 0.5 / np.sqrt(points)
    better = ratio < 0.97 and hit > luck
    head = (
        f"{name}: лучше простой догадки — ошибка {ratio - 1:+.0%}, "
        f"направление {hit:.0%}."
        if better
        else f"{name}: не лучше простой догадки — ошибка {ratio - 1:+.0%}, направление "
        f"{hit:.0%} (случайность даёт до {luck:.0%})."
    )
    return "\n".join(
        [head, "", *rows, "", f"Точек: {points}, вперёд на {HORIZON} свечи."]
    )


async def main() -> None:
    from bitbot.market.market_scanner import profile_market

    name = os.getenv("FORECASTER", "chronos").strip().lower()
    if name not in MODELS:
        raise SystemExit(f"Прогнозист «{name}» неизвестен")
    profile = os.getenv("SAC_PROFILE") or "bluechip"
    tf = str(_MARKET_PROFILES.get(profile, {}).get("timeframe", "15m"))
    closes: Dict[str, np.ndarray] = {}
    async with profile_market(profile, COINS) as (loader, symbols):
        for sym in symbols:
            if len(closes) >= COINS:
                break
            df = await loader.get_paginated_history(sym, tf, months=1)
            if df is not None and len(df) >= CONTEXT * 3:
                closes[sym] = df["close"].to_numpy(float)
    if not closes:
        raise SystemExit("Не нашлось монет с историей")
    print(report(name, MODELS[name](), closes))


if __name__ == "__main__":
    asyncio.run(main())
