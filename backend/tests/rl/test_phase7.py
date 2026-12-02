"""Phase 7: реестр моделей, допуск SAC, среда v2, оценка, датасет."""

import numpy as np
import pandas as pd
import pytest

from bitbot.domain import trading_modes as tm
from bitbot.ml import dataset as ds
from bitbot.ml import evaluation as ev
from bitbot.ml.model_registry import ModelRegistry, PromotionError

WF_OK = {"walk_forward": {"passed": True, "n_folds": 3}, "dataset_version": "abc"}


@pytest.fixture
def reg(tmp_path):
    return ModelRegistry(str(tmp_path / "registry.json"))


def _to(reg, mid, steps):
    """Продвигает модель на `steps` шагов с достаточными доказательствами."""
    evid = [
        WF_OK,
        {"approved_by": "owner"},
        {"approved_by": "owner", "paper_days": 14},
        {"approved_by": "owner", "shadow_days": 14},
        {"approved_by": "owner", "canary_days": 14},
    ]
    for e in evid[:steps]:
        reg.promote(mid, e, "t")


# ── реестр ────────────────────────────────────────────────────────────────────
def test_unregistered_cannot_execute(reg, tmp_path):
    assert reg.stage_of_path(str(tmp_path / "m.zip")) == "unregistered"
    assert not reg.is_executable(str(tmp_path / "m.zip"), paper=True)


def test_cannot_skip_or_promote_without_evidence(reg, tmp_path):
    reg.register("m1", str(tmp_path / "m.zip"))
    with pytest.raises(PromotionError):
        reg.promote("m1", {}, "t")  # нет walk-forward
    with pytest.raises(PromotionError):
        reg.promote(
            "m1",
            {"walk_forward": {"passed": True, "n_folds": 1}, "dataset_version": "x"},
            "t",
        )
    reg.promote("m1", WF_OK, "t")  # validated
    with pytest.raises(PromotionError):
        reg.promote("m1", {}, "t")  # нет approved_by
    reg.promote("m1", {"approved_by": "o"}, "t")  # paper
    with pytest.raises(PromotionError):
        reg.promote(
            "m1", {"approved_by": "o", "paper_days": 3}, "t"
        )  # мало дней на paper


def test_executable_stages_paper_vs_live(reg, tmp_path):
    p = str(tmp_path / "m.zip")
    reg.register("m1", p)
    _to(reg, "m1", 2)
    assert reg.stage_of_path(p) == "paper"
    assert reg.is_executable(p, paper=True) and not reg.is_executable(p, paper=False)
    for e in [
        {"approved_by": "o", "paper_days": 14},
        {"approved_by": "o", "shadow_days": 14},
        {"approved_by": "o", "canary_days": 14},
    ]:
        reg.promote("m1", e, "t")
    assert reg.stage_of_path(p) == "production" and reg.is_executable(p, paper=False)


def test_new_production_retires_old_and_rollback(reg, tmp_path):
    for mid in ("a", "b"):
        reg.register(mid, str(tmp_path / f"{mid}.zip"))
    _to(reg, "a", 5)
    _to(reg, "b", 5)
    assert reg.get("a")["stage"] == "retired" and reg.get("b")["stage"] == "production"
    back = reg.rollback("плохой дрейф", "owner")
    assert back["model_id"] == "a" and reg.get("a")["stage"] == "production"
    assert reg.get("b")["stage"] == "retired"
    assert reg.get("a")["history"][-1]["evidence"]["reason"].startswith("откат")


def test_demote_requires_reason_and_persists(reg, tmp_path):
    reg.register("m1", str(tmp_path / "m.zip"))
    with pytest.raises(PromotionError):
        reg.demote("m1", "rejected", "", "t")
    reg.demote("m1", "rejected", "нет эджа", "t")
    assert ModelRegistry(reg.path).get("m1")["stage"] == "rejected"


# ── допуск в SACSignal / режимы ───────────────────────────────────────────────
def test_overwritten_model_loses_approval(reg, tmp_path):
    """Переобучение перезаписывает файл: допуск был у старого файла, у нового его нет."""
    path = tmp_path / "m.zip"
    path.write_bytes(b"old weights")
    reg.register("m1", str(path))
    reg.approve_for_paper("m1", "owner")
    assert reg.is_executable(str(path), paper=True)
    path.write_bytes(b"new weights after retrain")
    assert reg.stage_of_path(str(path)) == "unregistered"
    path.write_bytes(b"old weights")  # откат на прежний файл возвращает его допуск
    assert reg.is_executable(str(path), paper=True)


def test_manual_paper_approval_only_paper(reg, tmp_path):
    path = tmp_path / "m.zip"
    path.write_bytes(b"w")
    reg.register("m1", str(path))
    with pytest.raises(PromotionError):
        reg.approve_for_paper("m1", "")  # нужно, кто допускает
    entry = reg.approve_for_paper("m1", "owner", "из приложения")
    assert (
        entry["stage"] == "paper" and entry["history"][-1]["evidence"]["manual_paper"]
    )
    assert not reg.is_executable(str(path), paper=False)  # в Live paper мало
    with pytest.raises(PromotionError):
        reg.approve_for_paper("m1", "owner")  # уже paper


def test_readiness_sac_not_approved():
    assert tm.readiness("dqn", sac_loaded=True, sac_approved=False) == (
        False,
        tm.REASON_SAC_NOT_APPROVED,
    )
    assert tm.readiness("ai", sac_loaded=False, sac_approved=False)[
        0
    ]  # без SAC не затронут
    assert tm.readiness("dqn", sac_loaded=True)[0]  # по умолчанию поведение прежнее


# ── оценка ────────────────────────────────────────────────────────────────────
def test_walk_forward_embargo_and_no_overlap():
    for tr, te in ev.walk_forward_splits(1000, 4, 400, 10):
        assert tr.max() + 10 < te.min()
        assert not set(tr) & set(te)
    with pytest.raises(ValueError):
        ev.walk_forward_splits(100, 4, 90, 10)


def test_bootstrap_deterministic_and_contains_mean():
    x = np.random.default_rng(1).normal(0.1, 1.0, 500)
    a, b = ev.block_bootstrap_ci(x), ev.block_bootstrap_ci(x)
    assert a == b and a[0] < x.mean() < a[1]


def _fold(edge, n=200, seed=0):
    base = np.random.default_rng(seed).normal(0, 0.01, n)
    model = base + edge
    return {
        "model": model,
        "baseline": base,
        "equity": 10_000 * np.cumprod(1 + model * 0.1),
    }


def test_promotion_verdict_gates():
    assert ev.promotion_verdict([_fold(0.005, seed=i) for i in range(3)])["passed"]
    no_edge = ev.promotion_verdict([_fold(0.0, seed=i) for i in range(3)])
    assert not no_edge["passed"]
    assert "folds" in ev.promotion_verdict([_fold(0.005)])["failed"]


def test_metrics_drawdown():
    m = ev.metrics(np.array([100, 120, 90, 100.0]), 365)
    assert m["max_drawdown"] == pytest.approx(0.25)


# ── датасет ───────────────────────────────────────────────────────────────────
def _df(n=50):
    idx = pd.date_range("2026-01-01", periods=n, freq="15min")
    return pd.DataFrame(
        {"a": np.arange(n, dtype=float), "b": np.sin(np.arange(n))}, index=idx
    )


def test_parquet_roundtrip_and_tamper_detection(tmp_path):
    p = str(tmp_path / "d.parquet")
    man = ds.save_parquet(_df(), p, {"tf": "15m"})
    df, man2 = ds.load_parquet(p)
    assert man == man2 and len(df) == 50
    t = _df()
    t.iloc[3, 0] = 999.0
    t.to_parquet(p, compression="zstd")
    with pytest.raises(ValueError):
        ds.load_parquet(p)


def test_version_changes_with_params_and_data():
    a = ds.build_manifest(_df(), {"x": 1})["dataset_version"]
    assert a != ds.build_manifest(_df(), {"x": 2})["dataset_version"]
    assert a != ds.build_manifest(_df(60), {"x": 1})["dataset_version"]


def test_causal_checks():
    with pytest.raises(ValueError):
        ds.check_causal(_df().iloc[::-1])
    nan = _df()
    nan.iloc[2, 0] = np.nan
    with pytest.raises(ValueError):
        ds.check_causal(nan)


def test_normalizer_fit_on_train_only():
    df = _df(100)
    train, test = df.iloc[:60], df.iloc[60:]
    stats = ds.fit_normalizer(train)
    assert ds.apply_normalizer(train, stats)["a"].mean() == pytest.approx(0, abs=1e-9)
    assert (
        ds.apply_normalizer(test, stats)["a"].mean() > 1
    )  # тест не центрируется по себе
