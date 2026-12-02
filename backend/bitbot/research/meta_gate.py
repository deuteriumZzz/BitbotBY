"""Настоящая вероятность сделки: по тому, чем кончались похожие решения бота.

«Уверенность» стратегии — не вероятность: сигналы на 86% закрывались в плюс в 31% случаев.
Здесь мета-модель учится на закрытых сделках, проверяется на более поздних и только тогда
может решать (`usable`). Переключатель `META_GATE` действует лишь при пройденной проверке.
Порог — не число из головы, а безубыточность: доля прибыльных сделок, при которой средний
выигрыш покрывает средний проигрыш этих же сделок (комиссии уже внутри результата).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from bitbot.ai.reliability.calibration import brier
from bitbot.ai.reliability.meta_model import MIN_CALIBRATION_SAMPLES, MetaModel
from bitbot.research import meta_dataset

BINS = (0.0, 0.65, 0.75, 0.85, 1.01)
TRAIN, CALIBRATE = (
    0.4,
    0.8,
)  # доли по времени: учёба, калибровка, последние 20% — проверка
MIN_EDGE_T = 2.5  # модель переучивают каждые полчаса: порог 2 случайность прошла бы
PRIOR_N = 20  # вес общей частоты, пока у стратегии мало сделок


def promised_vs_won(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Корзины уверенности: что обещал сигнал и сколько сделок вышло в плюс."""
    out = []
    rows = [r for r in rows if r.get("confidence")]
    for lo, hi in zip(BINS, BINS[1:]):
        part = [r for r in rows if lo <= float(r["confidence"] or 0) < hi]
        if part:
            out.append(
                {
                    "n": len(part),
                    "promised": round(
                        float(np.mean([r["confidence"] for r in part])), 3
                    ),
                    "won": round(float(np.mean([r["win"] for r in part])), 3),
                }
            )
    return out


def break_even(rows: List[Dict[str, Any]]) -> Optional[float]:
    """Какая доля прибыльных сделок нужна, чтобы выйти в ноль при их обычных размерах."""
    wins = [r["pnl"] for r in rows if r["pnl"] > 0]
    losses = [-r["pnl"] for r in rows if r["pnl"] <= 0]
    if not wins or not losses:
        return None
    loss = float(np.mean(losses))
    return round(loss / (loss + float(np.mean(wins))), 3)


class MetaGate:
    """Обученная мета-модель вместе с проверкой и порогом безубыточности."""

    def __init__(self, rows: List[Dict[str, Any]]) -> None:
        n = len(rows)
        a, b = int(n * TRAIN), int(n * CALIBRATE)
        train = rows[:a]
        self._base = float(np.mean([r["win"] for r in train]))
        self._strategy: Dict[str, float] = {}
        for s in {r["strategy"] for r in train}:
            w = [r["win"] for r in train if r["strategy"] == s]
            self._strategy[s] = (sum(w) + PRIOR_N * self._base) / (len(w) + PRIOR_N)
        X = np.array([self._features(r) for r in rows])
        y = np.array([float(r["win"]) for r in rows])
        self._model = MetaModel().fit(X[:a], y[:a], X[a:b], y[a:b])
        self.edge_t = self._edge(self._model.predict_proba(X[b:]), y[b:], y[:b].mean())
        self.need = break_even(rows)
        self.usable = bool(
            b - a >= MIN_CALIBRATION_SAMPLES
            and self.need is not None
            and self.edge_t >= MIN_EDGE_T
        )

    @staticmethod
    def _edge(p: NDArray[Any], y: NDArray[Any], base: float) -> float:
        """Во сколько своих ошибок модель точнее ответа «всегда средняя частота».

        Сравнение по сделкам, которых модель не видела. Вердикт `MetaModel.evaluate`
        здесь не годится: он смотрит только на знак разницы, и шум проходил его в
        трети случаев.
        """
        d = (base - y) ** 2 - (p - y) ** 2
        se = float(np.std(d, ddof=1)) / np.sqrt(len(d))
        return float(np.mean(d)) / se if se > 0 else 0.0

    def _features(self, r: Dict[str, Any]) -> List[float]:
        regime = str(r.get("regime") or "")
        return [
            float(r.get("confidence") or 0.0),
            float(r.get("side") == "sell"),
            float(regime == "trending_up"),
            float(regime == "trending_down"),
            self._strategy.get(str(r.get("strategy") or ""), self._base),
        ]

    def check(self, rec: Dict[str, Any]) -> Dict[str, Any]:
        """Рекомендация бота → {p, need, allow}."""
        row = {**rec, "side": rec.get("action"), "regime": rec.get("_regime")}
        p = float(self._model.predict_proba(np.array([self._features(row)]))[0])
        need = self.need or 1.0
        return {"p": round(p, 3), "need": need, "allow": p >= need}


def fit(path: str = "") -> Optional[MetaGate]:
    """Мета-модель по журналу; None — данных мало или все исходы одинаковые."""
    rows, _ = meta_dataset.build(path or meta_dataset.ledger_path())
    if len(rows) < meta_dataset.NEED or len({r["win"] for r in rows}) < 2:
        return None
    return MetaGate(rows)


def summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Для приложения: обещания против итогов и готовность мета-модели."""
    out: Dict[str, Any] = {
        "bins": promised_vs_won(rows),
        "break_even": break_even(rows),
        "honest": None,
        "ready": False,
    }
    rows = [r for r in rows if r.get("confidence")]
    if rows:
        p = np.array([float(r["confidence"] or 0) for r in rows])
        y = np.array([float(r["win"]) for r in rows])
        out["honest"] = brier(p, y) < brier(np.full(len(y), y.mean()), y)
    if len(rows) >= meta_dataset.NEED and len({r["win"] for r in rows}) == 2:
        gate = MetaGate(rows)
        out["ready"] = gate.usable
    return out
