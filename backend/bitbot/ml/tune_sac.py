"""Подбор параметров обучения SAC (Optuna): скорость, размер сети, дальновидность.

Подбор видит только первую половину истории — ту, что обучение и так считает учебной: учится на
её начале и торгует её конец. Вторую половину, на которой `train_sac` выносит вердикт, он не
трогает: иначе параметры подогнались бы под экзамен. Результат — `models/best_hyperparams*.json`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import multiprocessing as mp
import os
import sys
import time
from typing import Any, Dict, List, Tuple

from bitbot.ml import train_sac as ts
from bitbot.ml.sac_env import Coin, run_policy

logger = logging.getLogger(__name__)

TRIALS = int(os.getenv("OPTUNA_TRIALS", "30"))
TIMESTEPS = 20_000
COINS = int(os.getenv("TUNE_TOP_N", "12"))
STUDY = 0.7  # доля первой половины, на которой попытка учится
PARALLEL = 3

_data: Tuple[Any, ...] = ()


def split(coins: List[Coin]) -> Tuple[List[Coin], List[Coin]]:
    """(учёба, проверка) внутри первой половины истории."""
    first = min(int(c.ts[0]) for c in coins)
    exam = ts.time_folds(coins)[0][0]  # здесь у train_sac заканчивается только учёба
    border = first + int((exam - first) * STUDY)
    gap = ts.EMBARGO * int((coins[0].ts[1] - coins[0].ts[0]))
    study = [c.between(0, border - gap) for c in coins]
    check = [c.between(border, exam) for c in coins]
    ok = [(a, b) for a, b in zip(study, check) if len(a) > 500 and len(b) > 300]
    if not ok:
        raise ValueError("Не хватает истории для подбора")
    stats = ts.fit_stats([a for a, _ in ok])

    def norm(c: Coin) -> Coin:
        return c.with_features(ts.normalize(c.features, stats))

    return [norm(a) for a, _ in ok], [norm(b) for _, b in ok]


def suggest(trial: Any) -> Dict[str, Any]:
    return {
        "learning_rate": trial.suggest_float("learning_rate", 3e-5, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512]),
        "tau": trial.suggest_float("tau", 0.002, 0.05, log=True),
        "gamma": trial.suggest_float("gamma", 0.8, 0.97),
        "net_arch": trial.suggest_categorical("net_arch", ["tiny", "small", "medium"]),
    }


def evaluate(task: Tuple[int, Dict[str, Any]]) -> float:
    """Перевес над лучшим из «держать» и «не торговать», в единицах своей погрешности.

    Не доходность: на растущем отрезке её даёт любая сеть, которая просто купила и держит.
    """
    seed, params = task
    study, check, market, stop = _data
    model = ts.fit_ensemble(study, market, stop, TIMESTEPS, params, seed=seed, nets=1)
    s = ts.score(run_policy(model, check, market, stop))
    extra = s["model"] - s["baseline"]
    spread = float(extra.std())
    return float(extra.mean()) / spread * len(extra) ** 0.5 if spread else 0.0


def tune(
    coins: List[Coin], stop: float, path: str, trials: int = TRIALS
) -> Dict[str, Any]:
    import optuna

    global _data
    _data = (*split(coins), ts.market_type(), stop)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=42, constant_liar=True)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial(dict(ts.DEFAULTS))  # хуже нынешних параметров не станет
    began, done = time.time(), 0
    print(f'TUNE_PROGRESS:{{"trial": 0, "total": {trials}, "pct": 0}}', flush=True)
    linux = sys.platform.startswith("linux")
    while done < trials:
        batch = [study.ask() for _ in range(min(PARALLEL, trials - done))]
        tasks = [(t.number, suggest(t)) for t in batch]
        if linux:  # данные уже в памяти: процессы получают их без копии
            with mp.get_context("fork").Pool(len(tasks)) as pool:
                values = pool.map(evaluate, tasks)
        else:
            values = [evaluate(t) for t in tasks]
        for trial, value in zip(batch, values):
            study.tell(trial, value)
        done += len(batch)
        info = {
            "trial": done,
            "total": trials,
            "pct": round(done / trials * 100, 1),
            "best": round(study.best_value, 2),
            "eta_min": int((time.time() - began) / done * (trials - done) / 60),
        }
        print(f"TUNE_PROGRESS:{json.dumps(info)}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(study.best_params, f, indent=2)
    logger.info("Лучшее: %+.2f %s → %s", study.best_value, study.best_params, path)
    return dict(study.best_params)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-8s %(name)s — %(message)s"
    )
    profile = os.getenv("SAC_PROFILE", "")
    months = float(os.getenv("BT_MONTHS", str(ts.MONTHS)))
    coins = asyncio.run(ts.load_profile_coins(profile, COINS, months))
    if not coins:
        logger.error("Данные не загружены — прерываем")
        return 1
    tune(coins, ts.profile_stop(profile), ts.hyperparams_path(profile))
    return 0


if __name__ == "__main__":
    sys.exit(main())
