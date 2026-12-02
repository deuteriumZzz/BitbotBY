"""У каждого профиля монет своя модель SAC, свои монеты и параметры."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from bitbot.config.runtime import (
    active_market_type,
    active_profile,
    sac_model_path,
    set_active_market_type,
    set_active_profile,
    train_env,
)
from bitbot.market.market_scanner import MarketScanner, ProfileView, select_symbols
from bitbot.ml import sac_signal
from bitbot.ml.sac_features import FEATURE_NAMES, FEATURE_VERSION
from bitbot.ml.train_sac import hyperparams_path

PROFILES = ("bluechip", "altcoin", "meme")


@pytest.fixture(autouse=True)
def _restore_profile():
    before = active_profile(), active_market_type()
    yield
    set_active_profile(before[0])
    set_active_market_type(before[1])


def test_nothing_is_shared_between_profiles():
    envs = [train_env(p, m) for p in PROFILES for m in ("spot", "linear")]
    assert len({e["SAC_MODEL_PATH"] for e in envs}) == 6  # профиль × рынок
    for key in ("SAC_PROFILE", "BT_TIMEFRAME"):
        assert len({e[key] for e in envs}) == 3, key


def test_tuned_parameters_have_their_own_file(monkeypatch):
    names = set()
    for market in ("spot", "linear"):
        monkeypatch.setenv("MARKET_TYPE", market)
        names |= {hyperparams_path(p) for p in PROFILES}
    assert len(names) == 6


def test_bot_decides_with_the_model_of_the_chosen_profile_and_market(
    monkeypatch, tmp_path
):
    """Раньше при любом профиле и рынке загружалась одна модель блючипов."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    for name in ("sac_model", "sac_model_futures", "sac_model_altcoin_futures"):
        (tmp_path / f"models/{name}.zip").write_text(name)
        meta = {"feature_version": FEATURE_VERSION, "features": FEATURE_NAMES}
        (tmp_path / f"models/{name}.meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(sac_signal.Ensemble, "load", lambda p: p)

    set_active_profile("bluechip")
    set_active_market_type("linear")
    sig = sac_signal.SACSignal()
    assert sig._model == "models/sac_model_futures.zip"

    set_active_market_type("spot")
    assert sig.reload_if_updated() and sig._model == "models/sac_model.zip"

    set_active_market_type("linear")
    set_active_profile("altcoin")
    assert sig.reload_if_updated()
    assert sig._model == "models/sac_model_altcoin_futures.zip"

    set_active_market_type("spot")  # спотовой модели альткоинов нет — чужая не решает
    sig.reload_if_updated()
    assert sig._model is None and not sig.loaded and not sig.tradable

    set_active_profile("bluechip")
    assert sig.reload_if_updated() and sig.loaded
    assert sig._model == sac_model_path()


def test_training_takes_the_coins_the_profile_trades():
    vol = {f"C{i}": 1.5e9 - i * 1e7 for i in range(60)}  # 60 монет по убыванию
    vol |= {"DOGE": 4e8, "1000PEPE": 3e8}
    day = {"low": 1.0, "high": 1.05}
    tickers = {f"{b}/USDT": {"quoteVolume": v, **day} for b, v in vol.items()}

    async def fetch_tickers(params=None):
        return tickers

    api = SimpleNamespace(exchange=SimpleNamespace(fetch_tickers=fetch_tickers))

    def coins(profile: str, n: int) -> list:
        scanner = MarketScanner(api, None, rc=ProfileView(profile))  # type: ignore
        symbols, _ = asyncio.run(select_symbols(scanner, profile, n))
        return [s.split("/")[0] for s in symbols]

    assert coins("bluechip", 20)[:20] == [f"C{i}" for i in range(20)]
    # альткоины начинаются сразу за 20 блючипами, даже если их сканируют 100
    assert coins("altcoin", 100) == [f"C{i}" for i in range(20, 60)]
    assert coins("meme", 200) == ["DOGE", "1000PEPE"]
