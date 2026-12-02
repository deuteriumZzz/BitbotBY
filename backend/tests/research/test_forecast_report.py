import numpy as np

from bitbot.research.forecast_report import report


def _walk(n=1200):
    return 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.003, n)))


def test_verdict_tells_a_useless_forecaster_from_a_good_one():
    y = _walk()
    noise = np.random.default_rng(1)

    def bad(h, n):
        return {"median": h[-1] * (1 + noise.normal(0, 0.01, n))}

    def seer(h, n):  # знает будущее
        return {"median": y[len(h) : len(h) + n]}

    first = report("x", bad, {"A": y, "B": y, "C": y}).splitlines()[0]
    assert "не лучше простой догадки" in first
    assert "лучше простой догадки" in report("x", seer, {"A": y}).splitlines()[0]
    assert "не лучше" not in report("x", seer, {"A": y}).splitlines()[0]
