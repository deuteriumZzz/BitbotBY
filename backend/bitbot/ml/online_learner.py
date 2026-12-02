"""Автоматическое переобучение SAC: раз в N закрытых сделок профиля.

Режимы (`ONLINE_LEARNING_MODE`, меняется в приложении сразу):
  disabled — модель меняется только кнопками в «Обучении»;
  periodic — каждые `ONLINE_LEARNING_TRIGGER` сделок модель учится заново в фоне.

Новая модель заменяет прежнюю, только если прошла проверку и обыграла прежнюю на тех же монетах
и днях. Любая замена снова ждёт допуска владельца (см. model_registry). Монеты, модель и
счётчик сделок — свои у каждого профиля и рынка.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import defaultdict
from typing import Any, Awaitable, Callable, Dict, Optional

from bitbot.config import entrypoints, keys
from bitbot.config.runtime import (
    active_market_type,
    active_profile,
    child_env,
    sac_model_path,
    train_env,
)
from bitbot.config.settings import Config
from bitbot.infra.heavy_job import limit_env, lower_priority

logger = logging.getLogger(__name__)

JOB_TTL = 6 * 3600


def is_better(res: Dict[str, Any]) -> bool:
    """Заменять ли модель: прошла проверку и лучше прежней на тех же данных."""
    if not res.get("passed"):
        return False
    prev = res.get("prev_pct")
    return prev is None or float(res.get("cmp_pct", 0.0)) > float(prev)


class OnlineLearner:
    def __init__(
        self,
        redis_client: Any = None,
        notify: Optional[Callable[[str], Awaitable[Any]]] = None,
    ) -> None:
        self._redis = redis_client
        self._notify = notify
        self._counts: Dict[str, int] = defaultdict(int)
        self._task: "asyncio.Task[None] | None" = None

    async def on_trade_closed(self, profile: str = "", market: str = "") -> None:
        """Сделка закрыта: считаем её профилю и рынку, где она была открыта."""
        mode = self._live("ONLINE_LEARNING_MODE", Config.ONLINE_LEARNING_MODE)
        if mode != "periodic":
            return
        every = max(
            1,
            int(self._live("ONLINE_LEARNING_TRIGGER", Config.ONLINE_LEARNING_TRIGGER)),
        )
        profile, market = profile or active_profile(), market or active_market_type()
        count = self._count_trade(profile, market)
        if count % every or (self._task and not self._task.done()):
            return
        logger.info("Автообучение: %d сделок профиля %s, начинаю", count, profile)
        self._task = asyncio.create_task(self._retrain(profile, market, count, every))

    def _live(self, key: str, default: Any) -> Any:
        """Значение, выбранное в приложении; не выбирали — то, с чем бот запущен."""
        try:
            raw = self._redis.redis_client.get(f"{keys.HOT_PREFIX}{key}")
            raw = raw.decode() if isinstance(raw, bytes) else raw
            return json.loads(raw) if isinstance(raw, str) else default
        except Exception:
            return default

    def _count_trade(self, profile: str, market: str) -> int:
        """Сколько сделок профиля закрыто; счёт переживает перезапуск бота."""
        name = f"{profile or 'default'}:{market}"
        try:
            return int(self._redis.redis_client.incr(keys.ONLINE_TRADES_PREFIX + name))
        except Exception:  # без Redis — счёт до перезапуска
            self._counts[name] += 1
            return self._counts[name]

    async def _retrain(self, profile: str, market: str, count: int, every: int) -> None:
        from bitbot.config.runtime import RuntimeConfig

        rc = RuntimeConfig(redis_client=self._redis)
        # Замок общий с кнопкой «Обучить»: два обучения одновременно не идут.
        if not rc.try_start_job("sac", "auto", JOB_TTL):
            logger.info("Автообучение: другое обучение уже идёт — пропускаю")
            return
        try:
            res = await self._train(rc, profile, market)
            await self._tell(self._swap(res, profile, market), res, count, every)
        except Exception as exc:
            logger.error("Автообучение не удалось: %s", exc)
        finally:
            rc.end_job("sac")
            self._clean(profile, market)

    @staticmethod
    def _new_path(profile: str, market: str) -> str:
        return sac_model_path(profile, market)[: -len(".zip")] + "_new.zip"

    async def _train(self, rc: Any, profile: str, market: str) -> Dict[str, Any]:
        proc = await asyncio.create_subprocess_exec(
            *entrypoints.python_m(entrypoints.TRAIN_SAC),
            env=limit_env(
                {
                    **os.environ,
                    **child_env(),
                    "PYTHONPATH": entrypoints.package_root(),
                    **train_env(profile, market),
                    "TRAIN_TOP_N": str(rc.get_train_top_n()),
                    "TOTAL_TIMESTEPS": str(rc.hot("TOTAL_TIMESTEPS") or 50_000),
                    "TRAIN_MIN_CANDLES": str(rc.hot("TRAIN_MIN_CANDLES") or 2880),
                    "SAC_MODEL_PATH": self._new_path(profile, market),
                    "SAC_PREV_MODEL_PATH": sac_model_path(profile, market),
                }
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=lower_priority(),
        )
        out, err = await proc.communicate()
        for line in out.decode(errors="replace").splitlines():
            if line.startswith("TRAIN_RESULT:"):
                return dict(json.loads(line[len("TRAIN_RESULT:") :]))
        raise RuntimeError(err.decode(errors="replace")[-300:] or "обучение без итога")

    def _swap(self, res: Dict[str, Any], profile: str, market: str) -> bool:
        """Ставит новую модель на место прежней, если она лучше."""
        from bitbot.ml.model_registry import register_trained
        from bitbot.ml.train_sac import backup_model, meta_path

        new, current = self._new_path(profile, market), sac_model_path(profile, market)
        if not is_better(res) or not os.path.exists(new):
            return False
        backup_model(current)
        os.replace(meta_path(new), meta_path(current))
        os.replace(new, current)
        register_trained(current, profile, res)
        return True

    async def _tell(
        self, swapped: bool, res: Dict[str, Any], count: int, every: int
    ) -> None:
        prev = res.get("prev_pct")
        text = f"SAC {res.get('cmp_pct', res.get('sac_pct', 0.0)):+.1f}%" + (
            f", прежняя {prev:+.1f}%" if prev is not None else ""
        )
        logger.info(
            "Автообучение: %s, %s", "заменена" if swapped else "отклонена", text
        )
        if self._notify is not None:
            await self._notify(
                f"✅ Модель стала лучше ({count} сделок): {text}\nЖдёт вашего допуска: "
                "Обучение → Допуск к торговле"
                if swapped
                else f"➖ Новая модель не лучше прежней ({count} сделок): {text}\n"
                f"Оставлена прежняя. Повтор через {every} сделок"
            )

    def _clean(self, profile: str, market: str) -> None:
        from bitbot.ml.train_sac import meta_path

        new = self._new_path(profile, market)
        for leftover in (new, meta_path(new)):
            if os.path.exists(leftover):
                os.remove(leftover)
