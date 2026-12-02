"""Hybrid: SAC спорит с AI, только когда доказала, что предсказывает точнее."""

import random
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from bitbot.ai.analyzer import AIAnalyzer
from bitbot.research import ai_scoreboard as sb
from bitbot.signals.combiner import SignalCombiner
from bitbot.workers.bot import TradingBot

M = "sac_model.zip:1"


def rows(n, sac_right, ai_right, seed=1, model=M, per_block=5):
    """n вопросов, исход 50/50; SAC и AI правы с заданной вероятностью."""
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        y = rnd.randint(0, 1)
        sac_up = y if rnd.random() < sac_right else 1 - y
        ai_up = y if rnd.random() < ai_right else 1 - y
        out.append(
            {
                "y": y,
                "p": 0.6 if ai_up else 0.4,
                "sac": 0.5 if sac_up else -0.5,
                "model": model,
                "block": i // per_block,
            }
        )
    return out


def test_better_net_is_proven_and_weak_one_is_not():
    good = sb.duel(rows(400, 0.65, 0.52), M)
    assert good["proven"] and good["sac"] > good["ai"] and good["n"] == 400
    assert not sb.duel(rows(400, 0.5, 0.5), M)["proven"]
    assert not sb.duel(rows(400, 0.6, 0.75), M)["proven"]  # AI точнее


def test_random_net_almost_never_gets_the_vote():
    lucky = sum(sb.duel(rows(400, 0.5, 0.45, seed=s), M)["proven"] for s in range(200))
    assert lucky <= 5


def test_few_checks_or_one_day_prove_nothing():
    assert not sb.duel(rows(150, 0.8, 0.5), M)["proven"]
    assert not sb.duel(rows(400, 0.8, 0.5, per_block=100), M)["proven"]


def test_always_down_in_a_falling_market_is_not_a_prediction():
    falling = [
        {"y": int(i % 4 == 0), "p": 0.6, "sac": -1.0, "model": M, "block": i // 5}
        for i in range(400)
    ]
    d = sb.duel(falling, M)
    assert d["sac"] == 0.75 and d["ai"] == 0.25 and not d["proven"]


def test_retrained_model_starts_from_zero():
    d = sb.duel(rows(400, 0.9, 0.5), "sac_model.zip:2")
    assert d["n"] == 0 and not d["proven"]
    assert sb.duel(rows(5, 0.9, 0.5, model=""), "")["n"] == 0


def test_sac_answer_is_written_next_to_the_forecast_and_resolved():
    ai = AIAnalyzer.__new__(AIAnalyzer)
    seen = []
    ai._ledger = SimpleNamespace(write=lambda kind, **f: seen.append((kind, f)))
    ai._last_forecasts = [
        {"symbol": "A/USDT", "p_up": 0.7},
        {"symbol": "B/USDT", "p_up": 0.3},
    ]
    ai._sac_view = lambda s: (M, -0.4 if s == "A/USDT" else None)
    snaps = [{"symbol": s, "price": 100.0, "atr": 1.0} for s in ("A/USDT", "B/USDT")]
    ai._write_forecast("groq", "m", snaps, [])
    kind, rec = seen[0]
    assert kind == "ai_forecast" and rec["sac_model"] == M
    assert rec["items"][0]["sac"] == -0.4 and "sac" not in rec["items"][1]

    rec["ts"] = "2026-12-01T00:00:00+00:00"
    down = [[0, 100, 100.5, 98.0, 98.5, 1]]
    got = sb.resolve(rec, {"A/USDT": down, "B/USDT": down})
    row = got[f"{rec['ts']}|A/USDT|up"]
    assert (row["y"], row["sac"], row["model"]) == (0, -0.4, M) and row["block"] > 0
    assert sb.duel(got.values(), M)["n"] == 1


# ── Hybrid ────────────────────────────────────────────────────────────────────


def hybrid(votes, sac_action, forecast=None):
    rc = MagicMock()
    rc.get_mode.return_value = "hybrid"
    rc.get_signal_confidence.return_value = 0.55
    rc.get_market_type.return_value = "linear"
    rc.get_chronos_enabled.return_value = forecast is not None
    rec = {"symbol": "A/USDT", "action": "buy", "confidence": 0.7, "strategy": "ai"}
    ai = MagicMock(analyze=AsyncMock(return_value=[rec]), unavailable=False)
    sac = MagicMock(loaded=True, tradable=True, stop=0.05)
    sac.get_signal.return_value = {"action": sac_action, "confidence": 0.9}
    c = SignalCombiner(
        ai=ai,
        rc=rc,
        sac=sac,
        forecaster=MagicMock(predict_direction=lambda *a, **k: forecast),
    )
    c.sac_votes = lambda: votes
    return c


SNAPS = [
    {"symbol": "A/USDT", "price": 100.0, "atr": 1.0},
    {"symbol": "B/USDT", "price": 100.0, "atr": 1.0},
]


@pytest.mark.parametrize("sac_action", ["hold", "sell", "buy"])
async def test_unproven_sac_changes_nothing(sac_action):
    recs = await hybrid(False, sac_action).combine(SNAPS, 100.0)
    # сделка AI как есть, и своих сделок SAC не открывает (B/USDT)
    assert [(r["symbol"], r["confidence"]) for r in recs] == [("A/USDT", 0.7)]
    assert "sac_size" not in recs[0]


async def test_proven_sac_argues_as_before():
    assert await hybrid(True, "hold").combine(SNAPS[:1], 100.0) == []
    assert await hybrid(True, "sell").combine(SNAPS[:1], 100.0) == []
    agreed = await hybrid(True, "buy").combine(SNAPS[:1], 100.0)
    assert agreed[0]["confidence"] == pytest.approx(0.9 * 0.4 + 0.7 * 0.6)


async def test_forecaster_still_works_while_sac_is_silent():
    import pandas as pd

    data = {"A/USDT": pd.DataFrame({"close": [1.0, 2.0]})}
    for seen, conf in (("up", 0.75), ("down", 0.55), ("neutral", 0.7)):
        recs = await hybrid(False, "hold", seen).combine(SNAPS, 100.0, market_data=data)
        assert recs[0]["confidence"] == conf and recs[0]["chronos_signal"] == seen


async def test_hybrid_without_a_model_is_ai():
    c = hybrid(False, "hold")
    c.sac.loaded = c.sac.tradable = False
    assert len(await c.combine(SNAPS, 100.0)) == 1
    assert not c.decider_unavailable("hybrid")


@pytest.mark.parametrize(
    "tradable, duel, expected",
    [
        (True, {"proven": True, "model": M}, True),
        (False, {"proven": True, "model": M}, False),  # не допущена владельцем
        (True, {"proven": False, "model": M}, False),
        (True, {"proven": True, "model": "old"}, False),  # счёт прежней модели
        (True, {}, False),
    ],
)
def test_who_gets_the_vote(tradable, duel, expected):
    bot = SimpleNamespace(
        combiner=SimpleNamespace(sac=SimpleNamespace(tradable=tradable, model_id=M)),
        sac_duel=duel,
    )
    assert TradingBot._sac_can_argue(bot) is expected
