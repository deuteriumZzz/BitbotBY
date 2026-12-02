"""Мир, в котором учится нейросеть SAC: те же издержки, стоп и правила, что у бота.

Действие — сколько держать: от −1 (полный шорт) до +1 (полный лонг) от размера одной сделки;
на споте — от 0 до 1. Решение принято на закрытии свечи, исполняется по открытию следующей:
цены, которой наблюдатель ещё не знал, в сделке нет.

* Издержки: комиссия и проскальзывание с оборота, funding — в часы его выплат.
* Стоп-лосс профиля: цена дошла до него внутри свечи — позиция закрыта по стопу.
* Решение — раз в `DECIDE_EVERY` свечей, в ровные часы. На каждой свече движение в десятки раз
  больше того, что можно предугадать: сеть, решавшая на каждой, меняла сделку через раз и
  отдавала всё комиссиям.
* Мелкие поправки (меньше `BAND`) бот не делает, не делает их и среда.

`Coin` хранит историю монеты массивами: pandas внутри шага занимал 90% времени обучения.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from numpy.typing import NDArray

from bitbot.ml.sac_features import OBS_DIM, build_features, position_features

Array = NDArray[Any]

FEE = {"spot": 0.001, "linear": 0.00055}  # Bybit, обычный тариф, рыночный ордер
SLIPPAGE = 0.0003
BAND = 0.3  # меньшее изменение доли не исполняется: комиссия дороже поправки
DECIDE_EVERY = 4  # свечей: на 15m — раз в час
COST_EMPHASIS = 4.0
REWARD_SCALE = 100.0  # доходность свечи ~0.001: без масштаба сеть училась бы на шуме
EPISODE = 672  # свечей: неделя на 15m


def apply_band(exposure: float, target: float) -> float:
    """Доля после решения: мелкая поправка не делается, остаток у нуля закрывается."""
    if abs(target) < BAND:
        target = 0.0
    return exposure if abs(target - exposure) < BAND and target != 0.0 else target


def decision_candles(ts: Array) -> Array:
    """На каких свечах принимается решение: их закрытие попадает на ровный час (4 × 15m)."""
    if len(ts) < 2:
        return np.ones(len(ts), bool)
    step = int(np.median(np.diff(ts)))
    return np.asarray((np.asarray(ts) // step + 1) % DECIDE_EVERY == 0)


@dataclass(frozen=True)
class Coin:
    """История монеты: строка t признаков известна на закрытии свечи t."""

    symbol: str
    ts: Array
    features: Array
    open: Array
    high: Array
    low: Array
    close: Array
    funding: Array  # выплата на этой свече (доля), 0 — не час выплаты

    def __len__(self) -> int:
        return len(self.close)

    def part(self, start: int, stop: int) -> "Coin":
        cut = {
            k: getattr(self, k)[start:stop]
            for k in ("ts", "features", "open", "high", "low", "close", "funding")
        }
        return Coin(self.symbol, **cut)

    def between(self, t0: int, t1: int) -> "Coin":
        a, b = np.searchsorted(self.ts, [t0, t1])
        return self.part(int(a), int(b))

    def with_features(self, features: Array) -> "Coin":
        return Coin(
            self.symbol,
            self.ts,
            features,
            self.open,
            self.high,
            self.low,
            self.close,
            self.funding,
        )


def make_coin(symbol: str, df: pd.DataFrame) -> Coin:
    """Свечи (+ `btc_close`, `funding_rate`, `funding_pay`, если есть) → `Coin`."""
    feats = build_features(df)
    d = df.loc[feats.index]
    pay = d["funding_pay"] if "funding_pay" in d else pd.Series(0.0, index=d.index)
    px = {k: d[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    return Coin(
        symbol=symbol,
        ts=d["timestamp"].to_numpy(np.int64),
        features=feats.to_numpy(np.float32),
        funding=pay.fillna(0.0).to_numpy(float),
        **px,
    )


class Account:
    """Счёт одной монеты. Один шаг: решили на close t → open t+1 → close t+1."""

    def __init__(self, coin: Coin, market: str = "linear", stop: float = 0.05) -> None:
        self.coin, self.spot, self.stop = coin, market == "spot", stop
        self.cost_rate = FEE.get(market, FEE["linear"]) + SLIPPAGE
        self.t = 0
        self.equity = 1.0
        self.costs = self.funding_paid = 0.0
        self.stops = self.trades = 0
        self._flat()

    def _flat(self) -> None:
        self.exposure, self.entry, self.age = 0.0, 0.0, 0

    @property
    def pnl(self) -> float:
        """Ход цены в пользу позиции с момента входа."""
        if not self.exposure:
            return 0.0
        move = self.coin.close[self.t] / self.entry - 1.0
        return float(np.sign(self.exposure) * move)

    def step(self, target: Optional[float]) -> float:
        """Держать `target` (None — решения нет, всё как есть): лог-доходность за свечу."""
        c, n, before = self.coin, self.t + 1, self.equity
        new = self.exposure
        if target is not None:
            target = float(np.clip(target, 0.0 if self.spot else -1.0, 1.0))
            new = apply_band(self.exposure, target)
        o = float(c.open[n])
        ret = self.exposure * (o / float(c.close[self.t]) - 1.0)  # разрыв между свечами
        if new != self.exposure:
            cost = abs(new - self.exposure) * self.cost_rate
            ret -= cost
            self.costs += cost
            self.trades += 1
            if not new:
                self._flat()
            elif new * self.exposure <= 0:
                self.exposure, self.entry, self.age = new, o, 0
            else:
                if abs(new) > abs(self.exposure):  # долили: цена входа средняя
                    k = abs(self.exposure) / abs(new)
                    self.entry = self.entry * k + o * (1.0 - k)
                self.exposure = new
        if self.exposure:
            side = np.sign(self.exposure)
            level = self.entry * (1.0 - side * self.stop)
            worst = float(c.low[n] if side > 0 else c.high[n])
            if side * (worst - level) <= 0:  # дошли до стопа внутри свечи
                out = min(o, level) if side > 0 else max(o, level)
                ret += self.exposure * (out / o - 1.0)
                cost = abs(self.exposure) * self.cost_rate
                ret -= cost
                self.costs += cost
                self.stops += 1
                self._flat()
            else:
                ret += self.exposure * (float(c.close[n]) / o - 1.0)
                pay = self.exposure * float(c.funding[n])  # лонг платит при плюсе
                ret -= pay
                self.funding_paid += pay
                self.age += 1
        self.t = n
        self.equity = max(before * (1.0 + ret), 1e-6)
        return float(np.log(self.equity / before))

    def observation(self) -> Array:
        own = position_features(self.exposure, self.pnl, self.age)
        return np.concatenate([self.coin.features[self.t], own]).astype(np.float32)


class TradingEnv(gym.Env):  # type: ignore[type-arg]
    """Эпизод — случайная монета и случайная неделя: сеть не заучивает одну историю."""

    def __init__(
        self,
        coins: List[Coin],
        market: str = "linear",
        stop: float = 0.05,
        episode: int = EPISODE,
    ) -> None:
        super().__init__()
        self.coins = [c for c in coins if len(c) > 2]
        if not self.coins:
            raise ValueError("нет монет с историей")
        self.market, self.stop, self.episode = market, stop, episode
        low = 0.0 if market == "spot" else -1.0
        self.action_space = spaces.Box(low, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.account: Account = Account(self.coins[0], market, stop)

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[Array, Dict[str, Any]]:
        super().reset(seed=seed)
        coin = self.coins[int(self.np_random.integers(len(self.coins)))]
        last = max(0, len(coin) - self.episode)
        start = int(self.np_random.integers(last + 1))
        start += int(np.argmax(decision_candles(coin.ts[start : start + 8])))
        part = coin.part(start, start + self.episode)
        self.account = Account(part, self.market, self.stop)
        return self.account.observation(), {}

    def step(self, action: Array) -> Tuple[Array, float, bool, bool, Dict[str, Any]]:
        target: Optional[float] = float(np.asarray(action).ravel()[0])
        done, costs = False, self.account.costs
        reward = 0.0
        for _ in range(DECIDE_EVERY):  # решили раз, дальше держим до следующего решения
            reward += self.account.step(target)
            target = None
            done = self.account.t >= len(self.account.coin) - 1
            if done:
                break
        # В учёбе издержки весят больше, чем на деле: иначе сеть видит их плохо — шум цены
        # за час вдесятеро крупнее — и торгует ради шума. Проверка считает их как есть.
        reward -= (self.account.costs - costs) * COST_EMPHASIS
        # Конец недели — не проигрыш, а обрыв записи: truncated, а не terminated.
        return self.account.observation(), reward * REWARD_SCALE, False, done, {}


def run_policy(
    policy: Any, coins: List[Coin], market: str, stop: float
) -> List[Dict[str, Any]]:
    """Прогон обученной политики по монетам, все разом: `policy(obs[n, k]) → target[n]`."""
    accounts = [Account(c, market, stop) for c in coins if len(c) > 2]
    curves: List[List[float]] = [[1.0] for _ in accounts]
    held = [0] * len(accounts)
    decide = [decision_candles(a.coin.ts) for a in accounts]
    live = list(range(len(accounts)))
    while live:
        ask = [i for i in live if decide[i][accounts[i].t]]
        answers: Dict[int, float] = {}
        if ask:
            out = policy(np.stack([accounts[i].observation() for i in ask]))
            answers = {i: float(x) for i, x in zip(ask, out)}
        for i in live:
            accounts[i].step(answers.get(i))
            curves[i].append(accounts[i].equity)
            held[i] += accounts[i].exposure != 0
        live = [i for i in live if accounts[i].t < len(accounts[i].coin) - 1]
    return [
        {
            "symbol": a.coin.symbol,
            "ts": a.coin.ts,
            "equity": np.asarray(curve),
            "hold": a.coin.close / a.coin.close[0],
            "trades": a.trades,
            "stops": a.stops,
            "costs": a.costs,
            "in_market": held[i] / max(1, len(a.coin) - 1),
        }
        for i, (a, curve) in enumerate(zip(accounts, curves))
    ]
