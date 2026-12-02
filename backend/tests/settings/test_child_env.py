"""Режим бота для кода и дочерних процессов — явно, а не через копию в os.environ.

Раньше профиль и тип рынка копировались в os.environ: после рестарта копия
терялась (сделки altcoin писались в общий файл опыта), а сделки meme попадали
в файл bluechip, потому что путь к файлу считался в трёх местах по-разному.
"""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from bitbot.config import runtime
from bitbot.config.runtime.active import set_coin_picks
from bitbot.config.runtime.presets import CoinPick
from bitbot.config.settings import Config


@pytest.fixture(autouse=True)
def _reset_active():
    yield
    runtime.set_active_profile("")
    runtime.set_active_market_type("")


def test_child_env_follows_what_the_bot_runs_now():
    runtime.set_active_profile("meme")
    runtime.set_active_market_type("spot")
    set_coin_picks({"meme": CoinPick(7, max_range=30)})
    with patch.object(Config, "PAPER_TRADING", True):
        env = runtime.child_env()
    set_coin_picks({})
    picks = json.loads(env.pop("COIN_PICKS"))
    assert picks["meme"]["n"] == 7 and picks["meme"]["max_range"] == 30
    assert env == {
        "PAPER_TRADING": "true",
        "MARKET_TYPE": "spot",
        "SAC_PROFILE": "meme",
    }


def test_runtime_switches_do_not_touch_process_env(monkeypatch):
    for k in ("SAC_PROFILE", "MARKET_TYPE"):
        monkeypatch.delenv(k, raising=False)
    redis = MagicMock()
    redis.redis_client.get.return_value = None
    redis.redis_client.smembers.return_value = set()
    rc = runtime.RuntimeConfig(redis_client=redis)

    assert rc.apply_market_profile("altcoin") and rc.set_market_type("spot")

    assert runtime.active_profile() == "altcoin"
    assert runtime.active_market_type() == "spot"
    assert not {"SAC_PROFILE", "MARKET_TYPE"} & set(os.environ)
