"""Оркестратор AI: спрашивать только о монетах с согласием разных подходов и не чаще раза в час."""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from bitbot.ai import orchestrator as O
from bitbot.signals.combiner import SignalCombiner

DF = pd.DataFrame({"close": [1.0, 2.0]})


def registry(monkeypatch, votes):
    """votes: имя стратегии → что она говорит (имя определяет подход)."""
    monkeypatch.setattr(
        O, "STRATEGY_REGISTRY", {n: MagicMock(markets="both") for n in votes}
    )
    monkeypatch.setattr(
        O,
        "create_strategy",
        lambda n: MagicMock(generate_signal=lambda df: {"action": votes[n]}),
    )


THREE = {"ema_x": "buy", "rsi_x": "buy", "obv_x": "buy"}


@pytest.mark.parametrize(
    "votes, kind, expected",
    [
        (THREE, "futures", "buy"),
        ({**THREE, "bollinger": "sell"}, "futures", "buy"),
        ({**THREE, "bollinger": "sell", "squeeze": "sell"}, "futures", ""),
        # десять индикаторов тренда — один подход
        ({f"ema_{i}": "buy" for i in range(10)}, "futures", ""),
        ({n: "sell" for n in THREE}, "futures", "sell"),
        ({n: "sell" for n in THREE}, "spot", ""),
    ],
)
def test_side(monkeypatch, votes, kind, expected):
    registry(monkeypatch, votes)
    assert O.side_of(DF, kind) == expected


def test_disabled_and_broken_strategies_do_not_vote(monkeypatch):
    registry(monkeypatch, THREE)
    assert O.side_of(DF, "futures", {"obv_x"}) == ""
    monkeypatch.setattr(O, "create_strategy", MagicMock(side_effect=RuntimeError))
    assert O.side_of(DF, "futures") == ""


def test_same_question_once_an_hour(monkeypatch):
    side = {"v": "buy"}
    monkeypatch.setattr(O, "side_of", lambda *a: side["v"])
    orch, snaps = O.Orchestrator(), [{"symbol": "BTC/USDT"}, {"symbol": "NO/DATA"}]

    def ask(now):
        return [s["symbol"] for s in orch.pick(snaps, {"BTC/USDT": DF}, "f", (), now)]

    assert ask(0.0 + 1e6) == ["BTC/USDT"]
    assert ask(1e6 + 900) == []
    side["v"] = "sell"  # сторона сменилась — вопрос новый
    assert ask(1e6 + 1800) == ["BTC/USDT"]
    assert ask(1e6 + 1800 + O.REASK_S) == ["BTC/USDT"]
    orch.forget(snaps)  # AI не ответил
    assert ask(1e6 + 1801 + O.REASK_S) == ["BTC/USDT"]


class _AI:
    def __init__(self):
        self.asked, self.unavailable, self.down = [], False, False

    async def analyze(self, snapshots, balance):
        self.asked.append([s["symbol"] for s in snapshots])
        self.unavailable = self.down
        return []


def _combiner(on):
    rc = MagicMock()
    rc.get_mode.return_value = "ai"
    rc.get_signal_confidence.return_value = 0.6
    rc.get_market_type.return_value = "linear"
    rc.get_disabled_strategies.return_value = set()
    rc.hot.side_effect = lambda k: on if k == "AI_ORCHESTRATOR" else None
    return SignalCombiner(ai=_AI(), rc=rc, sac=MagicMock()), rc


async def test_switch_really_changes_what_ai_gets(monkeypatch):
    monkeypatch.setattr(O, "side_of", lambda df, *a: "buy" if len(df) == 2 else "")
    snaps = [{"symbol": "A/USDT", "price": 1.0}, {"symbol": "B/USDT", "price": 1.0}]
    data = {"A/USDT": DF, "B/USDT": DF.head(1)}

    off, _ = _combiner(False)
    await off.combine(snaps, 100.0, market_data=data)
    assert off.ai.asked == [["A/USDT", "B/USDT"]]

    on, rc = _combiner(True)
    await on.combine(snaps, 100.0, market_data=data)
    await on.combine(snaps, 100.0, market_data=data)  # тот же вопрос — запроса нет
    assert on.ai.asked == [["A/USDT"]]
    assert [c.args for c in rc.record_orchestrator.call_args_list] == [(1, 2), (0, 2)]


async def test_unanswered_question_is_asked_again(monkeypatch):
    monkeypatch.setattr(O, "side_of", lambda *a: "buy")
    c, _ = _combiner(True)
    c.ai.down = True
    for _i in range(2):
        await c.combine([{"symbol": "A/USDT"}], 100.0, market_data={"A/USDT": DF})
    assert len(c.ai.asked) == 2 and c.decider_unavailable("ai")
