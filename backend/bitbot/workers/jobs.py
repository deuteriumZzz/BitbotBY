"""Запуск фоновых задач бота (каталог задач — `bitbot.ops.jobs`).

Бэктест, обучение и тюнинг SAC, отчёты — отдельными процессами: бот продолжает
торговать. Прогресс уходит событиями `job.progress`, итог — событием `job.done`;
короткое уведомление приходит и в Telegram. Замок `RuntimeConfig.try_start_job`
не даёт запустить одну группу задач (например, обучение SAC) дважды.
"""

import asyncio
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from bitbot.config import entrypoints, keys
from bitbot.config.runtime import child_env
from bitbot.config.settings import Config
from bitbot.infra.heavy_job import limit_env, lower_priority
from bitbot.ml.model_registry import (
    MODEL_METRICS,
    ModelRegistry,
    PromotionError,
    default_registry_path,
    is_worse,
    register_trained,
)
from bitbot.ml.train_sac import is_ready, latest_backup, restore_backup
from bitbot.ops.jobs import GROUPS, JOBS, JobSpec
from bitbot.storage.bot_bus import emit, error

logger = logging.getLogger(__name__)

BACKTEST_MONTHS = (3, 6, 12)
BACKTEST_COINS = (3, 5, 10)
REPORT_LIMIT = 3500  # столько хвоста отчёта показываем (как в Telegram)


_REPORT_SCRIPTS = {
    "alpha_report": entrypoints.ALPHA_REPORT,
    "live_divergence": entrypoints.LIVE_DIVERGENCE,
    "ai_isolation": entrypoints.AI_ISOLATION,
    "forecast_report": entrypoints.FORECAST_REPORT,
}


def _parse_train_result(stdout: str) -> "Dict[str, Any] | None":
    """Итог обучения SAC: строка `TRAIN_RESULT:{json}` в выводе процесса."""
    for line in stdout.splitlines():
        if line.startswith("TRAIN_RESULT:"):
            try:
                return json.loads(line[len("TRAIN_RESULT:") :])
            except ValueError as exc:
                logger.warning("Не удалось разобрать TRAIN_RESULT: %s", exc)
                return None
    return None


def _last_error(err: bytes) -> str:
    """Суть сбоя для уведомления: последняя строка с ошибкой, а не хвост лога.

    Хвост stderr часто занят предупреждениями aiohttp о незакрытых сессиях,
    и настоящая причина в уведомление не попадала.
    """
    text = err.decode(errors="replace")
    for line in reversed(text.splitlines()):
        if "Unclosed" in line or not line.strip():
            continue
        if "Error" in line or "Exception" in line or " ERROR " in line:
            return line.strip()[-300:]
    return text[-300:]


class JobRunner:
    def __init__(self, bot: Any) -> None:
        self._bot = bot
        self._tasks: Dict[str, "asyncio.Task[None]"] = {}

    @property
    def _r(self) -> Any:
        return self._bot.redis.redis_client

    @property
    def _rc(self) -> Any:
        return self._bot._runtime_config

    def release_stale(self) -> None:
        """Бот только запустился: задачи прошлого запуска умерли вместе с ним.

        Иначе их замок держал бы кнопку занятой до истечения срока — до суток.
        """
        for group in GROUPS:
            self._rc.end_job(group)
        for job in JOBS:
            self._clear_progress(job)

    # ── Запуск ────────────────────────────────────────────────────────────────

    def start(
        self, job: str, profile: str = "", months: int = 3, coins: int = 5
    ) -> Dict[str, Any]:
        spec = JOBS.get(job)
        if spec is None:
            return error("unknown_job", "Такой задачи нет.")
        if profile and profile not in self._rc.profile_ids():
            return error("unknown_profile", "Такого профиля нет.")
        if months not in BACKTEST_MONTHS or coins not in BACKTEST_COINS:
            return error("bad_choice", "Такого периода или числа монет нет.")
        task = self._tasks.get(spec.group)
        if (task and not task.done()) or not self._rc.try_start_job(
            spec.group, "app", spec.ttl
        ):
            return error("busy", f"«{spec.title}» уже выполняется — дождитесь конца.")
        self._tasks[spec.group] = asyncio.create_task(
            self._run(spec, profile, months, coins)
        )
        return {"started": True, "job": job}

    def rollback(self, profile: str = "") -> Dict[str, Any]:
        """Меняет модель профиля (на выбранном рынке) местами с прежней."""
        if profile and profile not in self._rc.profile_ids():
            return error("unknown_profile", "Такого профиля нет.")
        model = (
            self._rc.get_sac_model_path_for_profile(profile)
            if profile
            else self._rc.get_sac_model_path()
        )
        if not latest_backup(model):
            return error("no_backup", "Прежней версии этой модели нет.")
        if self._rc.running_jobs(["sac"]):
            return error("busy", "Идёт обучение — откат подождёт его конца.")
        restore_backup(model)
        emit(self._r, "model.rolled_back", {"profile": profile})
        return {"rolled_back": True}

    # ── Допуск моделей SAC ────────────────────────────────────────────────────

    def models(self) -> Dict[str, Any]:
        """По профилю: есть ли файл модели, её стадия и проверка при обучении."""
        out = []
        for pid in self._rc.profile_ids():
            path = self._rc.get_sac_model_path_for_profile(pid)
            entry = ModelRegistry(default_registry_path(path)).find_by_path(path)
            out.append(
                {
                    "profile": pid,
                    "exists": is_ready(path),
                    "trained": (
                        int(os.path.getmtime(path)) if is_ready(path) else None
                    ),
                    "stage": entry["stage"] if entry else "unregistered",
                    "model_id": entry and entry["model_id"],
                    "metrics": (entry or {}).get("metrics") or {},
                    "trades": self._rc.get_online_trades(pid),
                }
            )
        return {"models": out, "paper": bool(Config.PAPER_TRADING)}

    def approve(self, profile: str) -> Dict[str, Any]:
        """Допуск модели профиля к Paper по кнопке владельца в приложении."""
        if profile not in self._rc.profile_ids():
            return error("unknown_profile", "Такого профиля нет.")
        path = self._rc.get_sac_model_path_for_profile(profile)
        if not is_ready(path):
            return error("no_model", "Модели этого профиля нет — сначала обучите её.")
        if self._rc.running_jobs(["sac"]):
            return error("busy", "Идёт обучение — допуск подождёт его конца.")
        reg = ModelRegistry(default_registry_path(path))
        entry = reg.find_by_path(path) or register_trained(path, profile, None)
        if entry is None:
            return error("registry_failed", "Не удалось внести модель в реестр.")
        try:
            entry = reg.approve_for_paper(
                entry["model_id"], "owner", "кнопка в приложении"
            )
        except PromotionError as exc:
            return error("not_allowed", str(exc))
        emit(self._r, "model.approved", {"profile": profile})
        return {"approved": True, "stage": entry["stage"]}

    # ── Выполнение ────────────────────────────────────────────────────────────

    async def _run(
        self, spec: JobSpec, profile: str = "", months: int = 3, coins: int = 5
    ) -> None:
        # Чью модель учим — по выбору на старте: за час его могли переключить.
        profile = profile or self._rc.get_market_profile()
        market = self._rc.get_market_type()
        self._rc.sync_active()  # отбор монет могли поменять только что
        emit(self._r, "job.progress", {"job": spec.id, "pct": 0, "profile": profile})
        try:
            if spec.id == "backtest":
                result = await self._backtest(profile, market, months, coins)
            elif spec.id == "train":
                result = await self._train_stage(self._train_env(profile), profile)
            elif spec.id == "tune":
                result = await self._tune(profile)
            else:
                result = await self._report(spec.id)
        except Exception as exc:
            logger.exception("job %s failed", spec.id)
            result = {"ok": False, "error": str(exc)[:200]}
        finally:
            self._rc.end_job(spec.group)
            self._clear_progress(spec.id)
        done = {"job": spec.id, "at": int(time.time()), **result}
        if spec.group in ("sac", "backtest"):  # у каждого профиля и рынка итог свой
            done["profile"], done["market"] = profile, market
        try:
            self._r.hset(keys.JOB_RESULTS, spec.id, json.dumps(done))
        except Exception as exc:
            logger.debug("job result not stored: %s", exc)
        emit(self._r, "job.done", done)
        await self._notify(spec, result)

    def _clear_progress(self, job: str) -> None:
        rc = self._rc
        if job == "backtest":
            rc.clear_backtest_progress()
        else:
            rc.clear_train_progress()
            rc.clear_tune_progress()

    async def _notify(self, spec: JobSpec, result: Dict[str, Any]) -> None:
        try:
            if result.get("ok"):
                text = f"✅ {spec.title}: готово (запущено из приложения)."
                if result.get("worse"):
                    text += " Модель не прошла проверку — допускать не советуем."
            else:
                text = f"❌ {spec.title}: {result.get('error', 'ошибка')}"
            await self._bot.telegram.notify(text)
        except Exception:
            logger.debug("job notification failed", exc_info=True)

    async def _exec(
        self,
        module: str,
        env: Dict[str, str],
        prefix: str = "",
        on_line: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[int, str, str]:
        """Запускает модуль из реестра entrypoints; строки `PREFIX:{json}` отдаёт в on_line."""
        proc = await asyncio.create_subprocess_exec(
            *entrypoints.python_m(module),
            # тяжёлая фоновая задача: ниже приоритет и потолок потоков, чтобы не
            # тормозить торговый цикл (backend/bitbot/infra/heavy_job.py)
            env=limit_env(
                {
                    **os.environ,
                    **child_env(),  # режим бота сейчас (paper/live, рынок, профиль)
                    "PYTHONPATH": entrypoints.package_root(),
                    **env,  # своё у задачи (профиль обучения) — главнее
                }
            ),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            preexec_fn=lower_priority(),
        )
        lines: List[str] = []

        async def read_out() -> None:
            assert proc.stdout
            async for raw in proc.stdout:
                line = raw.decode(errors="replace").rstrip()
                lines.append(line)
                if prefix and on_line and line.startswith(prefix):
                    try:
                        on_line(json.loads(line[len(prefix) :]))
                    except ValueError:
                        pass

        async def read_err() -> bytes:
            assert proc.stderr
            return await proc.stderr.read()

        _, err = await asyncio.gather(read_out(), read_err())
        await proc.wait()
        return (proc.returncode or 0, "\n".join(lines), _last_error(err))

    # ── Задачи ────────────────────────────────────────────────────────────────

    async def _backtest(
        self, profile: str, market: str, months: int, coins: int
    ) -> Dict[str, Any]:
        """Проверка стратегий на выбранных профиле, периоде и числе монет.

        Выбор действует только на этот прогон: настройки бота он не меняет.
        """
        env = {
            "BT_PROFILE": profile,
            "BT_MONTHS": str(months),
            "BT_TOP_N": str(coins),
            "BT_MIN_CONF": str(self._rc.get_signal_confidence(Config.PAPER_TRADING)),
            "MARKET_TYPE": str(market),
            # Числа стратегий не подбираются, отделять часть истории незачем: иначе
            # «3 месяца» были бы 18 днями и десятком сделок на стратегию.
            "BT_HOLDOUT_RATIO": "0",
        }

        def progress(info: Dict[str, Any]) -> None:
            info = {**info, "profile": profile}
            self._rc.set_backtest_progress(info)
            emit(self._r, "job.progress", {"job": "backtest", **info})

        code, _, err = await self._exec(
            entrypoints.BACKTEST, env, "BACKTEST_PROGRESS:", progress
        )
        if code != 0:
            return {"ok": False, "error": err or "бэктест упал"}
        try:
            with open(
                os.path.join("data", "backtest_results.json"), encoding="utf-8"
            ) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return {"ok": True, "n": 0}
        results = data.get("results", [])
        need = int(data.get("min_trades", 0))
        enough = [r for r in results if r.get("total_trades", 0) >= need]
        best = max(enough, key=lambda r: r.get("sharpe_ratio", -9), default=None)
        return {
            "ok": True,
            "n": len(results),
            "enough": len(enough),  # у скольких хватило сделок, чтобы судить
            "months": data.get("months"),
            "timeframe": data.get("timeframe"),
            "coins": data.get("coins"),
            "significant": data.get("significant"),
            "best": best
            and {
                "strategy": best["strategy"],
                "sharpe": round(best["sharpe_ratio"], 2),
                "trades": best["total_trades"],
            },
        }

    def _train_env(self, profile: str) -> Dict[str, str]:
        """Окружение обучения, как в Telegram: набор монет и таймфрейм из профиля."""
        rc = self._rc
        cfg = rc.get_market_profile_config(profile) if profile else {}
        return {
            "SAC_MODEL_PATH": rc.get_sac_model_path_for_profile(profile),
            "TRAIN_TOP_N": str(cfg.get("train_top_n", 20)),
            "BT_TIMEFRAME": str(cfg.get("timeframe", "15m")),
            "SAC_PROFILE": profile or "",
            "MARKET_TYPE": str(rc.get_market_type()),
            # меняются в «Обучении» сразу, без перезапуска бота
            "TOTAL_TIMESTEPS": str(rc.hot("TOTAL_TIMESTEPS") or 50_000),
            "TRAIN_MIN_CANDLES": str(rc.hot("TRAIN_MIN_CANDLES") or 2880),
        }

    async def _train_stage(
        self, env: Dict[str, str], profile: str = ""
    ) -> Dict[str, Any]:
        self._rc.clear_train_progress()

        def progress(info: Dict[str, Any]) -> None:
            info = {**info, "profile": profile}  # чью модель учим — видно на экране
            self._rc.set_train_progress(info)
            emit(self._r, "job.progress", {"job": "train", **info})

        code, out, err = await self._exec(
            entrypoints.TRAIN_SAC, env, "TRAIN_PROGRESS:", progress
        )
        model = env["SAC_MODEL_PATH"]
        if code != 0 or not os.path.exists(model):
            return {"ok": False, "error": err or "обучение не завершилось"}
        res = _parse_train_result(out)
        register_trained(model, profile, res)
        return {
            "ok": True,
            **{k: res[k] for k in MODEL_METRICS if res and k in res},
            "worse": is_worse(res),
        }

    async def _tune(self, profile: str = "") -> Dict[str, Any]:
        """Тюнинг (Optuna), затем обучение с найденными параметрами."""
        env = self._train_env(profile)  # свои монеты, таймфрейм и файлы профиля

        def progress(info: Dict[str, Any]) -> None:
            info = {**info, "profile": profile}
            self._rc.set_tune_progress(info)
            emit(self._r, "job.progress", {"job": "tune", **info})

        code, _, err = await self._exec(
            entrypoints.TUNE_SAC,
            env,
            "TUNE_PROGRESS:",
            progress,
        )
        if code != 0:
            return {"ok": False, "error": err or "тюнинг не завершился"}
        emit(self._r, "job.progress", {"job": "tune", "stage": "train", "pct": 100})
        return await self._train_stage(env, profile)

    async def _report(self, job: str) -> Dict[str, Any]:
        code, out, err = await self._exec(
            _REPORT_SCRIPTS[job], {"FORECASTER": str(self._rc.get_forecaster())}
        )
        if code != 0:
            return {"ok": False, "error": err or "отчёт не получился"}
        text = out.strip()
        if len(text) > REPORT_LIMIT:
            text = "…\n" + text[-REPORT_LIMIT:]
        return {"ok": True, "output": text}
