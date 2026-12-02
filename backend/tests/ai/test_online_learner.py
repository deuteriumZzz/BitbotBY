"""Автообучение SAC: раз в N сделок профиля, замена — только на лучшую модель."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bitbot.config import keys
from bitbot.ml import model_registry
from bitbot.ml import online_learner as ol
from bitbot.ml.sac_features import FEATURE_NAMES, FEATURE_VERSION
from tests.infra.test_bot_bus import FakeRedis


class Redis(FakeRedis):
    def incr(self, key):
        value = int(self.get(key) or 0) + 1
        self.set(key, str(value))
        return value


@pytest.fixture
def redis():
    return SimpleNamespace(redis_client=Redis())


def _set(redis, mode="periodic", every=3):
    put = redis.redis_client.set
    put(keys.HOT_PREFIX + "ONLINE_LEARNING_MODE", json.dumps(mode))
    put(keys.HOT_PREFIX + "ONLINE_LEARNING_TRIGGER", json.dumps(every))


async def _trades(learner, n, profile="altcoin", market="linear"):
    for _ in range(n):
        await learner.on_trade_closed(profile, market)
        if learner._task:
            await learner._task


@pytest.mark.parametrize("mode", ["disabled", "online", "hybrid"])
async def test_off_and_removed_modes_do_nothing(redis, mode):
    _set(redis, mode)
    learner = ol.OnlineLearner(redis)
    learner._retrain = AsyncMock()
    await _trades(learner, 10)
    learner._retrain.assert_not_called()


async def test_every_profile_and_market_counts_its_own_trades(redis):
    _set(redis, every=3)
    learner = ol.OnlineLearner(redis)
    learner._retrain = AsyncMock()
    await _trades(learner, 2, "altcoin")
    await _trades(learner, 2, "meme")
    await _trades(learner, 2, "altcoin", "spot")
    learner._retrain.assert_not_called()
    again = ol.OnlineLearner(redis)  # перезапуск бота счёт не теряет
    again._retrain = AsyncMock()
    await _trades(again, 1, "altcoin")
    again._retrain.assert_called_once_with("altcoin", "linear", 3, 3)


@pytest.mark.parametrize(
    "res, better",
    [
        ({"passed": True}, True),
        ({"passed": True, "cmp_pct": 5.0, "prev_pct": 4.0}, True),
        ({"passed": True, "cmp_pct": 4.0, "prev_pct": 4.0}, False),
        ({"passed": False, "cmp_pct": 50.0, "prev_pct": 4.0}, False),
        ({}, False),
    ],
)
def test_only_a_proven_better_model_replaces_the_old_one(res, better):
    assert ol.is_better(res) is better


def _model(path: Path, tag: str):
    path.write_text(tag)
    meta = {"feature_version": FEATURE_VERSION, "features": FEATURE_NAMES, "tag": tag}
    path.with_suffix(".meta.json").write_text(json.dumps(meta))


@pytest.mark.parametrize("cmp_pct, kept", [(9.0, "new"), (1.0, "old")])
async def test_retraining_end_to_end(monkeypatch, tmp_path, redis, cmp_pct, kept):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    current = tmp_path / "models/sac_model_altcoin_futures.zip"
    _model(current, "old")
    seen = {}
    res = {"passed": True, "sac_pct": 7.0, "cmp_pct": cmp_pct, "prev_pct": 4.0}

    async def fake_exec(*args, env, **kw):
        seen.update(env)
        _model(Path(env["SAC_MODEL_PATH"]), "new")
        out = ("TRAIN_RESULT:" + json.dumps(res)).encode()
        return SimpleNamespace(communicate=AsyncMock(return_value=(out, b"")))

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    _set(redis, every=1)
    notify = AsyncMock()
    learner = ol.OnlineLearner(redis, notify=notify)
    await _trades(learner, 1)

    assert seen["SAC_PROFILE"] == "altcoin" and seen["MARKET_TYPE"] == "linear"
    assert seen["SAC_PREV_MODEL_PATH"].endswith(current.name)
    assert current.read_text() == kept
    assert json.loads(current.with_suffix(".meta.json").read_text())["tag"] == kept
    assert not list((tmp_path / "models").glob("*_new*"))  # черновик убран
    entry = model_registry.ModelRegistry(
        model_registry.default_registry_path(str(current))
    ).find_by_path(str(current))
    assert (entry is not None and entry["stage"] == "candidate") == (kept == "new")
    assert ("стала лучше" in notify.await_args.args[0]) == (kept == "new")
    assert redis.redis_client.get(keys.JOB_PREFIX + "sac") is None  # замок снят


async def test_failed_training_keeps_the_model_and_frees_the_lock(
    monkeypatch, tmp_path, redis
):
    monkeypatch.chdir(tmp_path)

    async def fake_exec(*args, **kw):
        return SimpleNamespace(communicate=AsyncMock(return_value=(b"", b"boom")))

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    _set(redis, every=1)
    learner = ol.OnlineLearner(redis, notify=MagicMock())
    await _trades(learner, 1)
    assert redis.redis_client.get(keys.JOB_PREFIX + "sac") is None
    learner._notify.assert_not_called()
