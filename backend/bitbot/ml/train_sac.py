"""Обучение нейросети SAC: одна модель на профиль монет и рынок.

Как устроена проверка. История (до двух лет) делится по датам. Первая половина — только учёба
и подбор параметров (`tune_sac`), остаток — `FOLDS` отрезков подряд. На каждом отрезке модель учится заново на всём, что было
до него (с зазором), и торгует отрезок, которого не видела: с комиссией, проскальзыванием,
funding и стопом. Каждая пятая монета в учёбу не идёт совсем: так видно, знает ли сеть рынок
или выучила конкретные графики. Итог — вердикт `promotion_verdict` после всех издержек.

На каждом отрезке учатся `NETS` сетей с разного случайного начала, решает их среднее: удача
одной сети не должна сойти за умение.

Сохраняется модель последнего отрезка: она видела больше всего данных. Она — кандидат;
торгует только после допуска владельца (см. `model_registry`).

Запуск: `python -m bitbot.ml.train_sac` (окружение задаёт бот, см. `runtime.train_env`).
Прогресс — строки `TRAIN_PROGRESS:{json}`, итог — `TRAIN_RESULT:{json}`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing as mp
import os
import shutil
import sys
import time
from datetime import datetime
from glob import glob
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from bitbot.ml import dataset as ds
from bitbot.ml import evaluation as ev
from bitbot.ml.sac_env import DECIDE_EVERY, Coin, TradingEnv, make_coin, run_policy
from bitbot.ml.sac_features import FEATURE_NAMES, FEATURE_VERSION
from bitbot.ml.sac_net import Ensemble, Net, from_sb3

logger = logging.getLogger(__name__)

FOLDS = 4
NETS = 3
MIN_TRAIN = 0.5  # доля истории только для учёбы
EMBARGO = 672  # свечей между учёбой и проверкой: окна признаков не пересекаются
UNSEEN_EVERY = 5  # каждая пятая монета — только для проверки
_MAX_CANDLES = 24 * 2880  # на монету: два года на 15m, восемь месяцев на 5m
_MAX_TOTAL = 1_500_000  # на все монеты: больше не помещается в память
MONTHS = 24.0
_NET = {"tiny": [32, 32], "small": [64, 64], "medium": [128, 128], "large": [256, 256]}
# Пока параметры не подобраны. Выбраны на первом отрезке и на искусственных рядах: сеть находит
# и сильную, и слабую закономерность, а на чистом шуме почти не торгует. Сеть крупнее или
# «дальновиднее» (gamma ближе к 1) меняла сделку через раз и отдавала всё комиссиям.
DEFAULTS: Dict[str, Any] = {
    "learning_rate": 3e-4,
    "batch_size": 256,
    "tau": 0.01,
    "gamma": 0.9,
    "net_arch": "small",
}


# ── Файлы модели ──────────────────────────────────────────────────────────────


def market_type() -> str:
    """spot — только лонг; linear — лонг и шорт."""
    return "spot" if os.getenv("MARKET_TYPE", "linear") == "spot" else "linear"


def hyperparams_path(profile: str) -> str:
    """Параметры, подобранные для профиля и рынка: у каждой модели свой файл."""
    suffix = f"_{profile}" if profile in ("altcoin", "meme") else ""
    futures = "_futures" if market_type() != "spot" else ""
    return f"models/best_hyperparams{suffix}{futures}.json"


def meta_path(model_path: str) -> str:
    """Паспорт модели: версия признаков, нормализация, стоп. Без него файл бесполезен."""
    return model_path[: -len(".zip")] + ".meta.json"


def read_meta(model_path: str) -> Optional[Dict[str, Any]]:
    """Паспорт, если модель обучена нынешним движком; иначе None (её надо переобучить)."""
    try:
        with open(meta_path(model_path), encoding="utf-8") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None
    same = meta.get("feature_version") == FEATURE_VERSION
    return meta if same and meta.get("features") == FEATURE_NAMES else None


def is_ready(model_path: str) -> bool:
    return os.path.exists(model_path) and read_meta(model_path) is not None


def _backups(path: str) -> List[str]:
    return sorted(glob(path.replace(".zip", "_????????_??????.zip")))


def latest_backup(path: str) -> str:
    """Прежняя версия именно этой модели, которую ещё можно использовать; '' — нет."""
    return next((b for b in reversed(_backups(path)) if is_ready(b)), "")


def backup_model(path: str, keep: int = 2) -> str:
    """Копия модели с паспортом перед заменой; хранятся последние `keep`."""
    if not os.path.exists(path):
        return ""
    copy = path.replace(".zip", f"_{datetime.now():%Y%m%d_%H%M%S}.zip")
    shutil.copy2(path, copy)
    if os.path.exists(meta_path(path)):
        shutil.copy2(meta_path(path), meta_path(copy))
    for old in _backups(path)[:-keep]:
        for f in (old, meta_path(old)):
            if os.path.exists(f):
                os.remove(f)
    return copy


def restore_backup(path: str) -> bool:
    """Меняет модель местами с прежней: повторный откат вернёт всё обратно."""
    target = latest_backup(path)
    if not target:
        return False
    # Сначала убираем прежнюю в сторону: копия текущей может получить то же имя (секунды).
    held = [(f, f + ".restore") for f in (target, meta_path(target))]
    for src, dst in held:
        os.replace(src, dst)
    backup_model(path)
    os.replace(held[1][1], meta_path(path))
    os.replace(held[0][1], path)
    return True


def save_model(model: Ensemble, path: str, meta: Dict[str, Any]) -> None:
    """Паспорт и модель: сначала во временные файлы, чтобы бот не прочёл половину."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path[: -len(".zip")] + "_saving"
    model.save(tmp + ".zip")
    with open(tmp + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    os.replace(tmp + ".json", meta_path(path))
    os.replace(tmp + ".zip", path)


# ── Данные ────────────────────────────────────────────────────────────────────


def add_context(
    df: pd.DataFrame, btc: Optional[pd.DataFrame], funding: Optional[pd.DataFrame]
) -> pd.DataFrame:
    """Свечи монеты + цена BTC на то же время + funding: известная ставка и выплата."""
    out = df.sort_values("timestamp").drop_duplicates("timestamp")
    out = out.reset_index(drop=True)
    if btc is not None:
        price = btc.drop_duplicates("timestamp").set_index("timestamp")["close"]
        out["btc_close"] = out["timestamp"].map(price).ffill()
    if funding is not None and len(funding):
        f = funding.sort_values("timestamp")
        ts, rate = f["timestamp"].to_numpy(np.int64), f["rate"].to_numpy(float)
        # Ставка известна с момента выплаты; выплата ложится на свечу, где она случилась.
        step = int(out["timestamp"].diff().median())
        known = np.searchsorted(ts, out["timestamp"].to_numpy(np.int64) + step) - 1
        out["funding_rate"] = np.where(known >= 0, rate[np.clip(known, 0, None)], 0.0)
        paid = np.diff(known, prepend=known[0]) > 0
        out["funding_pay"] = np.where(paid, out["funding_rate"], 0.0)
    return out


async def load_profile_coins(profile: str, top_n: int, months: float) -> List[Coin]:
    """Монеты, которыми торгует профиль, на его таймфрейме: основа обучения и подбора."""
    from bitbot.market.data_quality import timeframe_seconds
    from bitbot.market.market_scanner import profile_market

    tf = os.getenv("BT_TIMEFRAME", "15m")
    most = min(_MAX_CANDLES, _MAX_TOTAL // max(top_n, 1))
    months = min(months, most * (timeframe_seconds(tf) or 900) / 86_400 / 30)
    need = int(os.getenv("TRAIN_MIN_CANDLES", "2880"))
    coins: List[Coin] = []
    async with profile_market(profile, top_n) as (loader, symbols):
        btc = await loader.get_paginated_history("BTC/USDT", tf, months=months)
        for sym in symbols:
            if len(coins) >= top_n:
                break
            try:
                df = await loader.get_paginated_history(sym, tf, months=months)
                if df is None or len(df) < need:
                    logger.info("Пропускаем %s: мало истории", sym)
                    continue
                df = df.tail(most)  # кэш мог накопить больше
                paid = (
                    await loader.get_funding_history(sym, int(df["timestamp"].min()))
                    if market_type() != "spot"
                    else None
                )
                coins.append(make_coin(sym, add_context(df, btc, paid)))
            except Exception as exc:
                logger.warning("Пропускаем %s: %s", sym, exc)
                continue
            logger.info("Загружено %s: %d свечей", sym, len(coins[-1]))
    return coins


# ── Обучение ──────────────────────────────────────────────────────────────────


def time_folds(coins: List[Coin], folds: int = FOLDS) -> List[Tuple[int, int, int]]:
    """Границы (конец учёбы, начало проверки, конец проверки) — общие даты для всех монет.

    Даты общие, потому что монеты ходят вместе: иначе модель училась бы на одной монете в
    те же дни, на которых её проверяют на другой.
    """
    first = min(int(c.ts[0]) for c in coins)
    last = max(int(c.ts[-1]) for c in coins) + 1
    step = int(np.median(np.diff(coins[0].ts)))
    start = first + int((last - first) * MIN_TRAIN)
    size = (last - start) // folds
    if size <= 200 * step or start - first <= 2 * EMBARGO * step:
        raise ValueError("Не хватает истории, чтобы отделить проверочный период")
    return [
        (start + k * size - EMBARGO * step, start + k * size, start + (k + 1) * size)
        for k in range(folds)
    ]


def split_unseen(coins: List[Coin]) -> Tuple[List[Coin], List[str]]:
    """(монеты для учёбы, имена тех, что только для проверки)."""
    if len(coins) < UNSEEN_EVERY:
        return coins, []
    unseen = {c.symbol for c in coins[UNSEEN_EVERY - 1 :: UNSEEN_EVERY]}
    return [c for c in coins if c.symbol not in unseen], sorted(unseen)


def fit_stats(coins: List[Coin]) -> Dict[str, Dict[str, float]]:
    """Нормализация — только по учебным данным."""
    table = pd.DataFrame(np.vstack([c.features for c in coins]), columns=FEATURE_NAMES)
    return ds.fit_normalizer(table)


def normalize(features: Any, stats: Dict[str, Dict[str, float]]) -> Any:
    mean = np.array([stats[n]["mean"] for n in FEATURE_NAMES], np.float32)
    std = np.array([stats[n]["std"] or 1.0 for n in FEATURE_NAMES], np.float32)
    return (np.asarray(features, np.float32) - mean) / std


def fit_model(
    coins: List[Coin],
    market: str,
    stop: float,
    timesteps: int,
    params: Dict[str, Any],
    seed: int = 0,
    on_step: Optional[Callable[[int], None]] = None,
) -> Any:
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback

    class Progress(BaseCallback):
        def _on_step(self) -> bool:
            if on_step is not None and self.num_timesteps % 1000 == 0:
                on_step(self.num_timesteps)
            return True

    kw = {**DEFAULTS, **params}
    arch = _NET.get(str(kw.pop("net_arch")), _NET["small"])
    model = SAC(
        "MlpPolicy",
        TradingEnv(coins, market, stop),
        seed=seed,
        device="cpu",
        verbose=0,
        ent_coef="auto_0.05",
        learning_starts=min(1000, timesteps // 4),
        buffer_size=min(200_000, max(10_000, timesteps)),
        train_freq=4,
        gradient_steps=2,
        policy_kwargs={"net_arch": arch},
        **kw,
    )
    model.learn(total_timesteps=timesteps, callback=Progress())
    return model


def _fit_one(args: Tuple[Any, ...]) -> Net:
    import torch

    torch.set_num_threads(1)  # сеть мала: второй поток её не ускоряет
    coins, market, stop, timesteps, params, seed, counter, slot = args

    def on_step(n: int) -> None:
        if counter is not None:
            counter[slot] = n

    return from_sb3(fit_model(coins, market, stop, timesteps, params, seed, on_step))


def fit_ensemble(
    coins: List[Coin],
    market: str,
    stop: float,
    timesteps: int,
    params: Dict[str, Any],
    seed: int = 0,
    nets: int = NETS,
    on_step: Optional[Callable[[int], None]] = None,
) -> Ensemble:
    """Несколько сетей с разного начала. В Linux (Docker) учатся одновременно."""
    tasks = [
        (coins, market, stop, timesteps, params, seed * 100 + i) for i in range(nets)
    ]
    if nets == 1 or not sys.platform.startswith("linux"):
        done = []
        for i, task in enumerate(tasks):
            done.append(_fit_one((*task, None, 0)))
            if on_step is not None:
                on_step(timesteps * (i + 1) // nets)
        return Ensemble(done)
    # fork: монеты уже в памяти и не копируются каждому процессу
    ctx = mp.get_context("fork")
    counter = ctx.Array("l", nets)
    with ctx.Pool(nets, initializer=_set_counter, initargs=(counter,)) as pool:
        jobs = pool.map_async(_fit_shared, [(*t, i) for i, t in enumerate(tasks)])
        while not jobs.ready():
            jobs.wait(5)
            if on_step is not None:
                on_step(int(sum(counter[:])) // nets)
        return Ensemble(jobs.get())


_counter: Any = None


def _set_counter(counter: Any) -> None:
    global _counter
    _counter = counter


def _fit_shared(args: Tuple[Any, ...]) -> Net:
    *task, slot = args
    return _fit_one((*task, _counter, slot))


def median_pct(curves: List[Any]) -> float:
    """Результат типичной монеты, %: среднее обманывает — его тянет одна выросшая в 7 раз."""
    return round(float(np.median([c[-1] / c[0] - 1.0 for c in curves])) * 100, 2)


def portfolio_returns(runs: List[Dict[str, Any]], key: str) -> Any:
    """Доходность по свечам равными долями во все монеты, у которых эта свеча есть."""
    cols = {
        r["symbol"]: pd.Series(r[key][1:] / r[key][:-1] - 1.0, index=r["ts"][1:])
        for r in runs
    }
    return pd.DataFrame(cols).sort_index().mean(axis=1).to_numpy()


def score(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Отрезок: модель против рынка. Базис — лучший из «держать» и «не торговать»."""
    model, hold = portfolio_returns(runs, "equity"), portfolio_returns(runs, "hold")
    base = hold if hold.sum() > 0 else np.zeros_like(hold)
    return {"model": model, "baseline": base, "equity": np.cumprod(1.0 + model)}


def train(
    coins: List[Coin],
    model_path: str,
    timesteps: int,
    stop: float = 0.05,
    params: Optional[Dict[str, Any]] = None,
    prev_path: str = "",
    folds: int = FOLDS,
    nets: int = NETS,
) -> Dict[str, Any]:
    """Обучает, проверяет по отрезкам, сохраняет модель и возвращает итог для приложения."""
    if not coins:
        raise ValueError("Нет монет с историей нужной длины")
    market = market_type()
    learn_coins, unseen = split_unseen(coins)
    bounds = time_folds(coins, folds)
    total, began = timesteps * len(bounds), time.time()

    def report(done: int, fold: int) -> None:
        left = (time.time() - began) / max(done, 1) * (total - done) / 60
        info = {
            "pct": round(done / total * 100, 1),
            "step": done,
            "total": total,
            "fold": fold,
            "folds": len(bounds),
            "eta_min": int(left),
        }
        print(f"TRAIN_PROGRESS:{json.dumps(info)}", flush=True)

    scores, rows, all_runs = [], [], []
    model: Optional[Ensemble] = None
    stats: Dict[str, Dict[str, float]] = {}
    tests: List[Coin] = []
    for k, (train_end, t0, t1) in enumerate(bounds):
        part = [c.between(0, train_end) for c in learn_coins]
        part = [c for c in part if len(c) > 2 * DECIDE_EVERY]
        tests = [
            c for c in (c.between(t0, t1) for c in coins) if len(c) > 2 * DECIDE_EVERY
        ]
        if not part or not tests:
            raise ValueError("Не хватает истории, чтобы отделить проверочный период")
        stats = fit_stats(part)
        part = [c.with_features(normalize(c.features, stats)) for c in part]
        model = fit_ensemble(
            part,
            market,
            stop,
            timesteps,
            params or {},
            seed=k,
            nets=nets,
            on_step=lambda n, k=k: report(k * timesteps + n, k + 1),  # type: ignore[misc]
        )
        ready = [c.with_features(normalize(c.features, stats)) for c in tests]
        runs = run_policy(model, ready, market, stop)
        s = score(runs)
        scores.append(s)
        all_runs.append(runs)
        rows.append(
            {
                "from": int(t0),
                "to": int(t1),
                "sac_pct": median_pct([r["equity"] for r in runs]),
                "bh_pct": median_pct([r["hold"] for r in runs]),
                "win": bool(s["model"].sum() > s["baseline"].sum()),
            }
        )
        logger.info("Отрезок %d/%d: %s", k + 1, len(bounds), rows[-1])
        report((k + 1) * timesteps, k + 1)

    verdict = ev.promotion_verdict(scores)
    flat = [r for runs in all_runs for r in runs]

    def chained(symbol: str, key: str) -> Any:
        parts = [r[key][-1] / r[key][0] for r in flat if r["symbol"] == symbol]
        return np.array([1.0, float(np.prod(parts))])

    names = sorted({r["symbol"] for r in flat})
    result: Dict[str, Any] = {
        "sac_pct": median_pct([chained(n, "equity") for n in names]),
        "bh_pct": median_pct([chained(n, "hold") for n in names]),
        "coins": len(names),
        "coins_profit": sum(bool(chained(n, "equity")[-1] > 1.0) for n in names),
        "folds": rows,
        "folds_won": sum(r["win"] for r in rows),
        "passed": bool(verdict["passed"]),
        "reasons": verdict["failed"],
        "in_market": round(float(np.mean([r["in_market"] for r in flat])), 3),
        "trades": int(sum(r["trades"] for r in flat)),
        "stops": int(sum(r["stops"] for r in flat)),
    }
    if unseen:
        result["unseen_pct"] = median_pct([chained(n, "equity") for n in unseen])
    prev = previous_score(prev_path or model_path, tests, market, stop)
    if prev is not None:
        result["prev_pct"], result["cmp_pct"] = prev, rows[-1]["sac_pct"]
    result["backup"] = backup_model(model_path)
    meta = {
        "feature_version": FEATURE_VERSION,
        "features": FEATURE_NAMES,
        "stats": stats,
        "market": market,
        "stop": stop,
        "coins": [c.symbol for c in learn_coins],
        "timesteps": timesteps,
        "result": result,
    }
    assert model is not None
    save_model(model, model_path, meta)
    return {**result, "model": model_path}


def previous_score(
    path: str, tests: List[Coin], market: str, stop: float
) -> Optional[float]:
    """Прежняя модель на последнем отрезке — тех же монетах и днях; None — её нет."""
    meta = read_meta(path)
    if meta is None or not os.path.exists(path):
        return None
    try:
        old = Ensemble.load(path)
        ready = [c.with_features(normalize(c.features, meta["stats"])) for c in tests]
        runs = run_policy(old, ready, market, stop)
        return median_pct([r["equity"] for r in runs])
    except Exception as exc:  # прежнюю модель не прочитать — сравнить не с чем
        logger.warning("Прежняя модель не прочиталась, сравнения не будет: %s", exc)
        return None


def profile_stop(profile: str) -> float:
    from bitbot.config.runtime.presets import _MARKET_PROFILES

    return float(str(_MARKET_PROFILES.get(profile, {}).get("sl_percent", 0.05)))


def load_params(profile: str) -> Dict[str, Any]:
    try:
        with open(hyperparams_path(profile), encoding="utf-8") as f:
            found = json.load(f)
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in found.items() if k in DEFAULTS}


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s — %(message)s"
    )
    profile = os.getenv("SAC_PROFILE", "")
    print('TRAIN_PROGRESS:{"pct": 0}', flush=True)
    coins = asyncio.run(
        load_profile_coins(
            profile,
            int(os.getenv("TRAIN_TOP_N", "20")),
            float(os.getenv("BT_MONTHS", str(MONTHS))),
        )
    )
    if not coins:
        logger.error("Данные не загружены — прерываем")
        return 1
    result = train(
        coins,
        os.getenv("SAC_MODEL_PATH", "models/sac_model.zip"),
        int(os.getenv("TOTAL_TIMESTEPS", "50000")),
        stop=profile_stop(profile),
        params=load_params(profile),
        prev_path=os.getenv("SAC_PREV_MODEL_PATH", ""),
    )
    print(f"TRAIN_RESULT:{json.dumps(result)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
