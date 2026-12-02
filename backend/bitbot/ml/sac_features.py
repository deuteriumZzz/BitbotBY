"""Что видит нейросеть SAC: одинаково в обучении и в торговле, без взгляда в будущее.

Признак в строке t использует только данные до t включительно: скользящие окна и EWM с
`adjust=False`. Это проверяется тестом: усечение ряда справа не меняет посчитанное. В
торговле хватает хвоста `MIN_TAIL` свечей: память EWM (span ≤ 50) к этому моменту затухает.

Кроме самой монеты сеть видит BTC (куда идёт весь рынок), а о себе — три числа
(`POSITION_FEATURES`): сколько держит, сколько на этом заработала и как давно вошла.
Набор или формулы изменились — меняйте `FEATURE_VERSION`: старая модель не загрузится.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray

FEATURE_VERSION = "2.2"
WARMUP = 680  # первые строки недостоверны (окна/EWM не прогреты) и отбрасываются
MIN_TAIL = 1000  # столько свечей бот и получает; EWM-память к концу ≈ 0
CLIP = 5.0

FEATURE_NAMES: List[str] = [
    "ret_1",
    "ret_4",
    "ret_16",
    "ret_96",
    "ret_672",
    "vol_16",
    "vol_64",
    "rsi",
    "macd_hist",
    "bb_pos",
    "atr_pct",
    "vol_z",
    "range_pct",
    "close_vs_ema50",
    "funding",
    "btc_ret_4",
    "btc_ret_16",
    "btc_ret_96",
    "btc_vol_16",
]
POSITION_FEATURES = ["exposure", "position_pnl", "position_age"]
OBS_DIM = len(FEATURE_NAMES) + len(POSITION_FEATURES)
AGE_SCALE = 96.0  # свечей: возраст сделки переводится в число порядка единицы
_PERCENT = (
    "ret_1",
    "ret_4",
    "ret_16",
    "ret_96",
    "ret_672",
    "vol_16",
    "vol_64",
    "atr_pct",
    "range_pct",
    "macd_hist",
    "btc_ret_4",
    "btc_ret_16",
    "btc_ret_96",
    "btc_vol_16",
)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50.0)


def position_features(exposure: float, pnl: float, age: float) -> NDArray[np.float32]:
    """О своей позиции: доля (минус — шорт), ход цены в её пользу, возраст в свечах."""
    return np.array(
        [exposure, np.clip(pnl * 10.0, -CLIP, CLIP), min(age / AGE_SCALE, CLIP)],
        np.float32,
    )


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Таблица признаков (первые WARMUP строк отброшены). Индекс сохраняется.

    `funding_rate` — последняя известная ставка, `btc_close` — цена BTC на ту же свечу;
    колонки нет — сеть видит нули (для BTC — его же собственное движение не дублируется).
    """
    need = {"open", "high", "low", "close", "volume"}
    if not need <= set(df.columns):
        raise ValueError(f"нужны колонки {sorted(need)}")
    c, h, l, v = (df[k].astype(float) for k in ("close", "high", "low", "volume"))
    if (c <= 0).any():
        raise ValueError("цены должны быть положительными")
    lr = np.log(c).diff()
    ema12, ema26 = (
        c.ewm(span=12, adjust=False).mean(),
        c.ewm(span=26, adjust=False).mean(),
    )
    macd = ema12 - ema26
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(
        axis=1
    )
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    vmean, vstd = v.rolling(48).mean(), v.rolling(48).std()
    if "funding_rate" in df:
        funding = df["funding_rate"].astype(float).fillna(0.0)
    else:
        funding = pd.Series(0.0, index=df.index)

    btc = (
        np.log(df["btc_close"].astype(float).ffill())
        if "btc_close" in df
        else pd.Series(0.0, index=df.index)
    )

    f = pd.DataFrame(
        {
            "ret_1": lr,
            "ret_4": np.log(c).diff(4),
            "ret_16": np.log(c).diff(16),
            # Сутки и неделя (на 15m): короче сети не видно, куда монета идёт вообще.
            "ret_96": np.log(c).diff(96) / 2.0,
            "ret_672": np.log(c).diff(672) / 5.0,
            "vol_16": lr.rolling(16).std(),
            "vol_64": lr.rolling(64).std(),
            "rsi": (_rsi(c) - 50.0) / 50.0,
            "macd_hist": hist / c,
            "bb_pos": (c - sma20) / (2 * sd20.replace(0, np.nan)),
            "atr_pct": atr / c,
            "vol_z": (v - vmean) / vstd.replace(0, np.nan),
            "range_pct": (h - l) / c,
            "close_vs_ema50": c / c.ewm(span=50, adjust=False).mean() - 1.0,
            "funding": funding,
            "btc_ret_4": btc.diff(4),
            "btc_ret_16": btc.diff(16),
            "btc_ret_96": btc.diff(96) / 2.0,
            "btc_vol_16": btc.diff().rolling(16).std(),
        },
        index=df.index,
    )[FEATURE_NAMES]
    f = f.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # доли → проценты: порядок величин признаков ~1, как у остальных
    for k in _PERCENT + ("funding",):
        f[k] = f[k] * 100.0
    return f.clip(-CLIP, CLIP).iloc[WARMUP:].astype(np.float32)


def latest_features(df_tail: pd.DataFrame) -> Optional[np.ndarray]:
    """Признаки последней свечи по хвосту истории; None, если истории недостаточно."""
    if len(df_tail) < WARMUP + 2:
        return None
    return build_features(df_tail.iloc[-MIN_TAIL:]).iloc[-1].to_numpy(dtype=np.float32)
