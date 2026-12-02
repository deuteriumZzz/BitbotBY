"""Движок SAC: признаки без будущего, честный счёт, проверка по отрезкам, файлы модели."""

import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from bitbot.ml import train_sac as ts
from bitbot.ml import tune_sac
from bitbot.ml.sac_env import (
    BAND,
    COST_EMPHASIS,
    DECIDE_EVERY,
    FEE,
    REWARD_SCALE,
    SLIPPAGE,
    Account,
    TradingEnv,
    apply_band,
    decision_candles,
    make_coin,
    run_policy,
)
from bitbot.ml.sac_features import FEATURE_NAMES, OBS_DIM, WARMUP, build_features
from bitbot.ml.sac_net import Ensemble, from_sb3
from tests.rl.conftest import STEP, T0, candles, flat_coin

COST = FEE["linear"] + SLIPPAGE

# ── признаки ──────────────────────────────────────────────────────────────────


def test_features_do_not_see_the_future():
    n = WARMUP + 400
    df = candles(n).assign(btc_close=candles(n, seed=9)["close"], funding_rate=1e-4)
    full, cut = build_features(df), build_features(df.iloc[: WARMUP + 300])
    pd.testing.assert_frame_equal(full.loc[cut.index], cut)
    assert list(full.columns) == FEATURE_NAMES and len(full) == 400


def test_network_sees_the_whole_market_not_only_its_coin():
    df = candles(1000)
    calm = build_features(df.assign(btc_close=50_000.0))
    storm = build_features(df.assign(btc_close=candles(1000, seed=3)["close"]))
    assert (calm[["btc_ret_4", "btc_vol_16"]] == 0).all().all()
    assert storm["btc_ret_16"].abs().max() > 0.1


def test_funding_is_known_after_it_was_paid_and_paid_once():
    df = candles(40)
    paid = pd.DataFrame({"timestamp": [T0 + 10 * STEP], "rate": [0.001]})
    out = ts.add_context(df, None, paid)
    assert out["funding_rate"].iloc[:10].eq(0).all()
    assert out["funding_rate"].iloc[10:].eq(0.001).all()
    assert out["funding_pay"].to_numpy().nonzero()[0].tolist() == [10]


# ── счёт ──────────────────────────────────────────────────────────────────────


def test_trade_is_filled_at_the_next_open_not_at_the_seen_close():
    # увидели 100, открытие следующей — 110, закрытие — 110: заработать нельзя
    a = Account(flat_coin([100, 110, 110], opens=[100, 110, 110]))
    a.step(1.0)
    assert a.equity == pytest.approx(1 - COST)
    assert a.entry == 110


def test_short_earns_on_a_fall_and_spot_cannot_short():
    a = Account(flat_coin([100, 90], opens=[100, 100]), stop=0.5)
    a.step(-1.0)
    assert a.equity == pytest.approx(1 + 0.10 - COST)
    spot = Account(flat_coin([100, 90], opens=[100, 100]), market="spot", stop=0.5)
    spot.step(-1.0)
    assert spot.equity == 1.0 and spot.trades == 0


def test_costs_are_paid_on_the_change_only():
    a = Account(flat_coin([100] * 6))
    for target in (1.0, 1.0, 0.5, 0.0):
        a.step(target)
    assert a.costs == pytest.approx(COST * (1 + 0 + 0.5 + 0.5)) and a.trades == 3


def test_stop_closes_inside_the_candle_like_the_bot_does():
    # закрытие 99, но внутри свечи было 90: стоп 5% сработал на 95
    a = Account(flat_coin([100, 99, 99], opens=[100, 100, 99], low=[100, 90, 99]))
    a.step(1.0)
    assert a.stops == 1 and a.exposure == 0
    assert a.equity == pytest.approx(1 - 0.05 - 2 * COST, abs=1e-6)
    up = Account(
        flat_coin([100, 101, 101], opens=[100, 100, 101], high=[100, 110, 101])
    )
    up.step(-1.0)
    assert up.stops == 1


def test_funding_long_pays_short_receives():
    coin = flat_coin([100, 100], funding=[0, 0.001])
    long, short = Account(coin), Account(coin)
    long.step(1.0)
    short.step(-1.0)
    assert short.equity - long.equity == pytest.approx(0.002)


def test_small_corrections_are_not_traded():
    assert apply_band(0.6, 0.6 + BAND / 2) == 0.6
    assert apply_band(1.0, 0.5) == 0.5
    assert apply_band(0.4, 0.2) == 0.0  # у нуля — закрыть, а не держать крошку


def test_network_decides_once_an_hour():
    coin = flat_coin([100.0] * 20)
    marks = decision_candles(coin.ts)
    assert marks.nonzero()[0].tolist() == [0, 4, 8, 12, 16]
    asked = []
    run_policy(
        lambda obs: asked.append(len(obs)) or [1.0] * len(obs), [coin], "linear", 0.5
    )
    assert len(asked) == 5
    env = TradingEnv([coin], episode=20)
    env.reset(seed=0)
    env.step(np.array([1.0]))
    assert env.account.t == DECIDE_EVERY and env.account.trades == 1


def test_costs_weigh_more_in_study_than_in_the_check():
    env = TradingEnv([flat_coin([100.0] * 20)], episode=20)
    env.reset(seed=0)
    _, reward, *_ = env.step(np.array([1.0]))
    assert env.account.costs == pytest.approx(COST)  # счёт — честный
    assert reward < -COST * REWARD_SCALE * COST_EMPHASIS


def test_episode_is_a_random_week_and_its_end_is_not_a_loss(trend_coins):
    env = TradingEnv(trend_coins, episode=50)
    starts = {int(env.reset(seed=i)[0][0] * 1e6) for i in range(20)}
    assert len(starts) > 10  # разные недели и монеты
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM,)
    for _ in range(13):  # 50 свечей — 13 решений
        _, _, terminated, truncated, _ = env.step(np.array([0.5]))
    assert truncated and not terminated


# ── проверка обучения ─────────────────────────────────────────────────────────


def test_folds_go_forward_in_time_with_a_gap():
    coins = [make_coin("A", candles(6000)), make_coin("B", candles(6000, seed=1))]
    bounds = ts.time_folds(coins)
    assert len(bounds) == ts.FOLDS == 4
    for train_end, t0, t1 in bounds:
        assert t0 - train_end == ts.EMBARGO * STEP and t1 > t0
    assert [b[1] for b in bounds[1:]] == [b[2] for b in bounds[:-1]]
    with pytest.raises(ValueError):
        ts.time_folds([make_coin("A", candles(1200))])


def test_some_coins_are_never_studied(trend_coins):
    learn, unseen = ts.split_unseen(trend_coins)
    assert len(learn) == 4 and unseen == ["T4/USDT"]
    assert ts.split_unseen(trend_coins[:3]) == (trend_coins[:3], [])


def test_typical_coin_is_not_the_lucky_one():
    lucky = [np.array([1.0, 7.0])] + [np.array([1.0, 0.95])] * 4
    assert ts.median_pct(lucky) == -5.0


def test_finds_a_real_pattern_and_says_so(trained):
    _, res = trained
    assert res["passed"] and res["folds_won"] == 3 and res["sac_pct"] > res["bh_pct"]
    assert res["unseen_pct"] > 0  # и на монете, которую не видела
    assert len(res["folds"]) == 3 and json.dumps(res)


def test_does_not_find_a_pattern_in_noise(tmp_path):
    coins = [make_coin(f"N{i}", candles(6000, seed=50 + i)) for i in range(4)]
    res = ts.train(coins, str(tmp_path / "m.zip"), 1500, nets=1, folds=3)
    assert not res["passed"] and res["reasons"]


def test_new_model_is_compared_with_the_old_one_on_the_same_days(
    trained, trend_coins, tmp_path
):
    path, first = trained
    assert "prev_pct" not in first  # сравнить было не с чем
    res = ts.train(
        trend_coins, str(tmp_path / "n.zip"), 600, prev_path=path, folds=3, nets=1
    )
    assert res["cmp_pct"] == res["folds"][-1]["sac_pct"] and "prev_pct" in res


# ── файлы ─────────────────────────────────────────────────────────────────────


def _model(path, text, version=ts.FEATURE_VERSION):
    path.write_text(text)
    meta = {"feature_version": version, "features": FEATURE_NAMES, "tag": text}
    (path.parent / (path.stem + ".meta.json")).write_text(json.dumps(meta))


def test_model_of_the_previous_engine_is_not_used(tmp_path):
    old = tmp_path / "sac_model.zip"
    old.write_text("v1")
    assert not ts.is_ready(str(old))  # паспорта нет
    _model(old, "v1", version="1.0")
    assert not ts.is_ready(str(old))
    _model(old, "v2")
    assert ts.is_ready(str(old))


def test_rollback_swaps_model_with_its_passport_and_back(tmp_path):
    path = tmp_path / "m.zip"
    _model(path, "old")
    assert ts.backup_model(str(path))
    _model(path, "new")
    for want in ("old", "new", "old"):
        assert ts.restore_backup(str(path))
        assert path.read_text() == want
        assert ts.read_meta(str(path))["tag"] == want
    assert not ts.restore_backup(str(tmp_path / "none.zip"))


def test_old_backups_are_removed_with_passports(tmp_path):
    path = tmp_path / "m.zip"
    for i in range(4):
        _model(tmp_path / f"m_2026010{i + 1}_000000.zip", str(i))
    _model(path, "now")
    ts.backup_model(str(path), keep=2)
    assert len(list(tmp_path.glob("m_????????_??????.zip"))) == 2
    assert len(list(tmp_path.glob("m_????????_??????.meta.json"))) == 2


def test_saved_model_has_everything_to_trade(trained):
    path, _ = trained
    meta = ts.read_meta(path)
    assert set(meta["stats"]) == set(FEATURE_NAMES)
    assert meta["market"] == "linear" and meta["stop"] == 0.05
    assert not [f for f in os.listdir(os.path.dirname(path)) if "saving" in f]


def test_progress_is_printed_for_the_app(trend_coins, tmp_path, capsys):
    ts.train(trend_coins, str(tmp_path / "p.zip"), 300, nets=1, folds=3)
    lines = [x for x in capsys.readouterr().out.splitlines() if "TRAIN_PROGRESS" in x]
    last = json.loads(lines[-1].split(":", 1)[1])
    assert last["pct"] == 100 and last["fold"] == last["folds"] == 3
    assert time.time() > 0


# ── сети ──────────────────────────────────────────────────────────────────────


def test_numpy_network_answers_exactly_like_the_trained_one(trend_coins):
    for market in ("linear", "spot"):
        model = ts.fit_model(trend_coins[:2], market, 0.05, 200, {"net_arch": "tiny"})
        obs = np.random.default_rng(0).normal(size=(64, OBS_DIM)).astype(np.float32)
        want = model.predict(obs, deterministic=True)[0].ravel()
        np.testing.assert_allclose(from_sb3(model)(obs), want, atol=1e-5)
        assert want.min() >= (0.0 if market == "spot" else -1.0)


def test_ensemble_is_the_mean_and_survives_the_file(trained, tmp_path):
    ens = Ensemble.load(trained[0])
    assert len(ens.nets) == 2
    obs = np.random.default_rng(1).normal(size=(5, OBS_DIM))
    np.testing.assert_allclose(ens(obs), (ens.nets[0](obs) + ens.nets[1](obs)) / 2)
    path = str(tmp_path / "copy.zip")
    ens.save(path)
    np.testing.assert_allclose(Ensemble.load(path)(obs), ens(obs))
    with pytest.raises(ValueError):
        Ensemble([])


def test_tuning_never_sees_the_exam(trend_coins):
    study, check = tune_sac.split(trend_coins)
    exam = ts.time_folds(trend_coins)[0][1]
    assert max(int(c.ts[-1]) for c in check) < exam
    for a, b in zip(study, check):
        assert a.ts[-1] < b.ts[0]


def test_tuning_saves_what_training_reads(trend_coins, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(tune_sac, "TIMESTEPS", 200)
    monkeypatch.chdir(tmp_path)
    best = tune_sac.tune(trend_coins, 0.05, ts.hyperparams_path("altcoin"), trials=2)
    assert ts.load_params("altcoin") == best and set(best) == set(ts.DEFAULTS)
    assert '"pct": 100' in capsys.readouterr().out
