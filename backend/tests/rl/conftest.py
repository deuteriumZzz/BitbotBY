import numpy as np
import pandas as pd
import pytest

from bitbot.ml.sac_env import make_coin

STEP = 900_000
# первая свеча закрывается на ровный час: на ней сеть и решает
T0 = 1_700_000_000_000 // (4 * STEP) * 4 * STEP + 3 * STEP


def candles(n=1400, seed=0, trend=False):
    """Свечи 15m: шум или направление, которое держится ~150 свечей."""
    rng = np.random.default_rng(seed)
    moves = rng.normal(0, 0.002, n)
    if trend:
        moves += np.repeat(rng.choice([-1, 1], n // 150 + 1), 150)[:n] * 0.0008
    close = 100 * np.exp(np.cumsum(moves))
    open_ = np.r_[close[0], close[:-1]]
    return pd.DataFrame(
        {
            "timestamp": T0 + np.arange(n) * STEP,
            "open": open_,
            "high": np.maximum(open_, close) * 1.0005,
            "low": np.minimum(open_, close) * 0.9995,
            "close": close,
            "volume": rng.lognormal(5, 0.3, n),
        }
    )


def flat_coin(closes, opens=None, low=None, high=None, funding=None, symbol="X/USDT"):
    """Монета с заданными ценами и нулевыми признаками — для проверки счёта."""
    from bitbot.ml.sac_env import Coin
    from bitbot.ml.sac_features import FEATURE_NAMES

    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]] if opens is None else np.asarray(opens, float)
    return Coin(
        symbol=symbol,
        ts=T0 + np.arange(len(c)) * STEP,
        features=np.zeros((len(c), len(FEATURE_NAMES)), np.float32),
        open=o,
        high=np.maximum(o, c) if high is None else np.asarray(high, float),
        low=np.minimum(o, c) if low is None else np.asarray(low, float),
        close=c,
        funding=np.zeros(len(c)) if funding is None else np.asarray(funding, float),
    )


@pytest.fixture(scope="session")
def trend_coins():
    return [
        make_coin(f"T{i}/USDT", candles(6000, seed=i, trend=True)) for i in range(5)
    ]


@pytest.fixture(scope="session")
def trained(trend_coins, tmp_path_factory):
    """Одно короткое обучение на все тесты: (путь, итог)."""
    from bitbot.ml import train_sac as ts

    path = str(tmp_path_factory.mktemp("models") / "sac_model_futures.zip")
    return path, ts.train(trend_coins, path, 3000, nets=2, folds=3)
