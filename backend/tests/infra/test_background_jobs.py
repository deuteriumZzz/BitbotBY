"""Фоновые задачи из приложения (backend/bitbot/workers/jobs.py)."""

import json
from unittest.mock import AsyncMock, MagicMock

from bitbot.ml.sac_features import FEATURE_NAMES, FEATURE_VERSION
from bitbot.ops import jobs as oj
from bitbot.workers import jobs as bj
from bitbot.workers.commands import BotCommands
from tests.infra.test_bot_bus import FakeRedis


class FakeProc:
    def __init__(self, out_lines, code=0, err=b""):
        self.returncode = code
        self._lines = [ln.encode() + b"\n" for ln in out_lines]
        self.stderr = MagicMock(read=AsyncMock(return_value=err))

        async def gen():
            for ln in self._lines:
                yield ln

        self.stdout = gen()

    async def wait(self):
        return self.returncode


class FakeRC:
    """RuntimeConfig с настоящим замком на словаре."""

    def get_online_trades(self, profile):
        return 7

    def __init__(self):
        self.locks, self.calls = {}, []
        self.model = "models/sac.zip"
        self.models = {}

    def try_start_job(self, group, source, ttl):
        if group in self.locks:
            return False
        self.locks[group] = source
        return True

    def end_job(self, group):
        self.locks.pop(group, None)

    def running_jobs(self, groups):
        return {g: self.locks[g] for g in groups if g in self.locks}

    def get_backtest_progress(self):
        return None

    get_train_progress = get_tune_progress = get_backtest_progress

    def get_market_type(self):
        return "linear"

    def get_job_results(self):
        return {"train": {"ok": True, "profile": "altcoin"}}

    def get_sac_model_path(self):
        return self.model

    def get_sac_model_path_for_profile(self, profile):
        return self.models.get(profile, self.model)

    def profile_ids(self):
        return ["bluechip", "altcoin", "meme"]

    def get_training_profiles(self):
        return [{"id": "altcoin"}]

    def get_market_profile(self):
        return "altcoin"

    def get_market_profile_config(self, name):
        return {"train_top_n": 30, "timeframe": "1h"}

    def get_signal_confidence(self, paper):
        return 0.6

    def __getattr__(self, name):  # set_*_progress / clear_*_progress
        return lambda *a, **k: self.calls.append((name, a))


def _setup(monkeypatch, procs):
    r, rc = FakeRedis(), FakeRC()
    bot = MagicMock()
    bot.redis.redis_client = r
    bot._runtime_config = rc
    bot.telegram.notify = AsyncMock()
    seen = []

    async def fake_exec(*args, **kwargs):
        seen.append((args, kwargs))
        return procs.pop(0)

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    return BotCommands(bot), bot, r, rc, seen


def _meta(tag):
    """Паспорт модели нынешнего движка."""
    return json.dumps(
        {"feature_version": FEATURE_VERSION, "features": FEATURE_NAMES, "tag": tag}
    )


def _model(path, text="m"):
    path.write_text(text)
    path.with_suffix(".meta.json").write_text(_meta(text))


def _types(r):
    return [m["type"] for _, m in r.published]


def _done(r):
    return [m["data"] for _, m in r.published if m["type"] == "job.done"][-1]


async def test_unknown_job_and_busy(monkeypatch):
    cmds, bot, r, rc, _ = _setup(monkeypatch, [FakeProc([])])
    assert (await cmds.run_job({"job": "nope"}))["error"]["code"] == "unknown_job"
    assert await cmds.run_job({"job": "alpha_report"}) == {
        "started": True,
        "job": "alpha_report",
    }
    # пока идёт — повторный запуск и запуск «из Telegram» отклоняются
    assert (await cmds.run_job({"job": "alpha_report"}))["error"]["code"] == "busy"
    await cmds._jobs._tasks["alpha_report"]
    assert rc.locks == {}  # замок снят


async def test_backtest_reports_progress_and_result(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "backtest_results.json").write_text(
        json.dumps(
            {
                "months": 12,
                "timeframe": "15m",
                "results": [
                    {"strategy": "a", "sharpe_ratio": -0.2, "total_trades": 10},
                    {"strategy": "b", "sharpe_ratio": 0.3, "total_trades": 200},
                ],
            }
        )
    )
    proc = FakeProc(['BACKTEST_PROGRESS:{"pct": 40, "step": 8}', "шум"])
    cmds, bot, r, rc, _ = _setup(monkeypatch, [proc])
    await cmds.run_job({"job": "backtest"})
    await cmds._jobs._tasks["backtest"]
    assert _types(r)[0] == "job.progress" and _types(r)[-1] == "job.done"
    assert any(m["data"].get("pct") == 40 for _, m in r.published)
    assert _done(r)["best"] == {"strategy": "b", "sharpe": 0.3, "trades": 200}
    info = {"pct": 40, "step": 8, "profile": "altcoin"}
    assert ("set_backtest_progress", (info,)) in rc.calls


async def test_backtest_runs_on_chosen_profile_period_and_coins(monkeypatch, tmp_path):
    """Выбор доходит до процесса, а настройки бота не трогает."""
    monkeypatch.chdir(tmp_path)
    cmds, bot, r, rc, seen = _setup(monkeypatch, [FakeProc([])])
    args = {"job": "backtest", "profile": "meme", "months": 6, "coins": 10}
    assert (await cmds.run_job(args))["started"]
    await cmds._jobs._tasks["backtest"]
    env = seen[0][1]["env"]
    assert (env["BT_PROFILE"], env["BT_MONTHS"], env["BT_TOP_N"]) == ("meme", "6", "10")
    assert env["MARKET_TYPE"] == "linear" and env["BT_MIN_CONF"] == "0.6"
    assert _done(r)["profile"] == "meme" and _done(r)["market"] == "linear"
    assert not [
        c for c in rc.calls if c[0].startswith("set_") and "progress" not in c[0]
    ]


async def test_backtest_rejects_choices_outside_the_list(monkeypatch):
    cmds, *_ = _setup(monkeypatch, [])
    for bad in ({"months": 120}, {"coins": 500}, {"months": "год"}):
        res = await cmds.run_job({"job": "backtest", **bad})
        assert res["error"]["code"] == "bad_choice"


def test_restart_frees_locks_of_dead_jobs(monkeypatch):
    cmds, _, _, rc, _ = _setup(monkeypatch, [])
    rc.locks = {"backtest": "app", "sac": "app"}
    cmds.release_stale_jobs()
    assert rc.locks == {}


async def test_train_uses_profile_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "sac.zip"
    model.write_text("m")
    result = {"sac_pct": 5.0, "bh_pct": 20.0, "passed": False}
    proc = FakeProc(
        ['TRAIN_PROGRESS:{"pct": 10}', "TRAIN_RESULT:" + json.dumps(result)]
    )
    cmds, bot, r, rc, seen = _setup(monkeypatch, [proc])
    rc.model = str(model)
    await cmds.run_job({"job": "train"})
    await cmds._jobs._tasks["sac"]
    env = seen[0][1]["env"]
    assert env["TRAIN_TOP_N"] == "30" and env["BT_TIMEFRAME"] == "1h"
    assert env["SAC_PROFILE"] == "altcoin"
    done = _done(r)
    assert done["ok"] and done["worse"] is True  # проверка преимущества не нашла
    bot.telegram.notify.assert_awaited()


async def test_tune_runs_two_stages(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "sac.zip"
    model.write_text("m")
    procs = [
        FakeProc(['TUNE_PROGRESS:{"pct": 50, "trial": 15, "total": 30}']),
        FakeProc(["TRAIN_RESULT:" + json.dumps({"sac_pct": 30, "passed": True})]),
    ]
    cmds, bot, r, rc, seen = _setup(monkeypatch, procs)
    rc.model = str(model)
    await cmds.run_job({"job": "tune"})
    await cmds._jobs._tasks["sac"]
    scripts = [a[0][-1] for a in seen]
    assert scripts == ["bitbot.ml.tune_sac", "bitbot.ml.train_sac"]
    assert _done(r)["ok"] and _done(r)["worse"] is False


async def test_failed_script_reports_error_and_frees_the_lock(monkeypatch):
    cmds, bot, r, rc, _ = _setup(monkeypatch, [FakeProc([], code=1, err=b"boom")])
    await cmds.run_job({"job": "live_divergence"})
    await cmds._jobs._tasks["live_divergence"]
    done = _done(r)
    assert done.pop("at") > 0
    assert done == {"job": "live_divergence", "ok": False, "error": "boom"}
    assert rc.locks == {}


async def test_report_output_is_trimmed(monkeypatch):
    big = ["x" * 100] * 80
    cmds, bot, r, rc, _ = _setup(monkeypatch, [FakeProc(big)])
    await cmds.run_job({"job": "ai_isolation"})
    await cmds._jobs._tasks["ai_isolation"]
    out = _done(r)["output"]
    assert out.startswith("…\n") and len(out) <= bj.REPORT_LIMIT + 3


async def test_rollback_swaps_only_that_profile_and_can_be_undone(
    monkeypatch, tmp_path
):
    cmds, bot, r, rc, _ = _setup(monkeypatch, [])
    alt, meme = tmp_path / "sac_altcoin_futures.zip", tmp_path / "sac_meme_futures.zip"
    rc.models = {"altcoin": str(alt), "meme": str(meme)}
    alt.write_text("new")
    meme.write_text("meme")
    (tmp_path / "sac_altcoin_futures.meta.json").write_text(_meta("new"))
    assert (await cmds.rollback_model({"profile": "altcoin"}))["error"][
        "code"
    ] == "no_backup"
    (tmp_path / "sac_altcoin_futures_20260101_000000.zip").write_text("old")
    (tmp_path / "sac_altcoin_futures_20260101_000000.meta.json").write_text(
        _meta("old")
    )
    rc.locks["sac"] = "app"  # идёт обучение — откат запрещён
    assert (await cmds.rollback_model({"profile": "altcoin"}))["error"][
        "code"
    ] == "busy"
    rc.locks.clear()
    assert (await cmds.rollback_model({"profile": "nope"}))["error"][
        "code"
    ] == "unknown_profile"

    assert await cmds.rollback_model({"profile": "altcoin"}) == {"rolled_back": True}
    stats = tmp_path / "sac_altcoin_futures.meta.json"
    assert (alt.read_text(), stats.read_text()) == ("old", _meta("old"))
    assert meme.read_text() == "meme"  # чужой профиль не тронут
    assert "model.rolled_back" in _types(r)
    await cmds.rollback_model({"profile": "altcoin"})  # передумали
    assert (alt.read_text(), stats.read_text()) == ("new", _meta("new"))


async def test_train_other_profile_uses_its_own_files(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    meme = tmp_path / "meme.zip"
    meme.write_text("new")
    proc = FakeProc(["TRAIN_RESULT:" + json.dumps({"sac_pct": 30.0, "passed": True})])
    cmds, bot, r, rc, seen = _setup(monkeypatch, [proc])
    rc.models = {"meme": str(meme)}
    bad = await cmds.run_job({"job": "train", "profile": "nope"})
    assert bad["error"]["code"] == "unknown_profile"
    await cmds.run_job({"job": "train", "profile": "meme"})
    await cmds._jobs._tasks["sac"]
    env = seen[0][1]["env"]
    assert env["SAC_PROFILE"] == "meme" and env["SAC_MODEL_PATH"] == str(meme)
    assert env["MARKET_TYPE"] == "linear" and env["TOTAL_TIMESTEPS"] == "50000"
    done = _done(r)
    assert (done["profile"], done["market"]) == ("meme", "linear")
    stored = json.loads(r.hgetall("bot:job_results")["train"])
    assert stored["sac_pct"] == 30.0 and stored["at"] > 0  # виден после перезагрузки


def test_status_reports_running_and_last_results():
    rc = FakeRC()
    rc.locks["sac"] = "telegram"
    st = oj.status(rc)
    assert st["running"] == {"sac": "telegram"} and st["last"]["train"]["ok"]


def test_job_groups_exclude_each_other_only_where_needed():
    assert oj.JOBS["train"].group == oj.JOBS["tune"].group == "sac"
    groups = {j.group for j in oj.JOBS.values()}
    assert len(groups) == 6


async def test_trained_model_needs_owner_approval(monkeypatch, tmp_path):
    """Обученная модель — кандидат: торгует только после кнопки допуска; переобучение снимает допуск."""
    monkeypatch.chdir(tmp_path)
    model = tmp_path / "sac.zip"
    _model(model)
    result = {"sac_pct": 25.0, "bh_pct": 20.0, "passed": True, "folds_won": 3}
    procs = [FakeProc(["TRAIN_RESULT:" + json.dumps(result)]) for _ in range(2)]
    cmds, bot, r, rc, _ = _setup(monkeypatch, procs)
    rc.model = str(model)
    await cmds.run_job({"job": "train"})
    await cmds._jobs._tasks["sac"]

    alt = next(
        m for m in (await cmds.model_status({}))["models"] if m["profile"] == "altcoin"
    )
    assert alt["exists"] and alt["stage"] == "candidate"
    assert alt["metrics"] == {**result, "worse": False}

    assert (await cmds.approve_model({"profile": "nope"}))["error"][
        "code"
    ] == "unknown_profile"
    res = await cmds.approve_model({"profile": "altcoin"})
    assert res == {"approved": True, "stage": "paper"}
    assert "model.approved" in _types(r)

    model.write_text("retrained")  # новое обучение перезаписало файл
    await cmds.run_job({"job": "train"})
    await cmds._jobs._tasks["sac"]
    alt = next(
        m for m in (await cmds.model_status({}))["models"] if m["profile"] == "altcoin"
    )
    assert alt["stage"] == "candidate"  # новый файл снова ждёт допуска


async def test_approve_without_model_file(monkeypatch, tmp_path):
    cmds, *_ = _setup(monkeypatch, [])
    cmds._bot._runtime_config.model = str(tmp_path / "missing.zip")
    assert (await cmds.approve_model({"profile": "meme"}))["error"][
        "code"
    ] == "no_model"
