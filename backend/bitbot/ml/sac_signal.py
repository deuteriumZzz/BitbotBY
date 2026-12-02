"""Нейросеть SAC в торговле: сколько держать по каждой монете.

Сеть видит ровно то, на чём училась (`sac_features`): закрытые свечи монеты, BTC, ставку
funding и свою позицию. Ответ — доля от −1 (полный шорт) до +1 (полный лонг) размера одной
сделки. По нему бот открывает сделку (`get_signal`), а открытую нейросетью — уменьшает или
закрывает (`keep_fraction`). Доля — не вероятность выигрыша: «0.8» значит «держать много».
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np
import pandas as pd

from bitbot.config.runtime import sac_model_path
from bitbot.config.settings import Config
from bitbot.ml.sac_features import MIN_TAIL, WARMUP, build_features, position_features
from bitbot.ml.sac_net import Ensemble

logger = logging.getLogger(__name__)

BTC = "BTC/USDT"
_HOLD: Dict[str, Any] = {"action": "hold", "confidence": 0.0, "source": "sac"}


def closed_candles(df: pd.DataFrame, now_ms: Optional[int] = None) -> pd.DataFrame:
    """Свечи с колонкой `timestamp` (мс) без последней незакрытой: сеть таких не видела."""
    out = df
    if "timestamp" not in out:
        index = pd.DatetimeIndex(out.index)
        out = out.assign(timestamp=index.astype("int64") // 1_000_000)
    elif not np.issubdtype(out["timestamp"].dtype, np.number):
        ts = pd.to_datetime(out["timestamp"], utc=True)
        out = out.assign(timestamp=ts.astype("int64") // 1_000_000)
    if len(out) < 2:
        return out
    step = int(out["timestamp"].diff().median())
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    return out.iloc[:-1] if int(out["timestamp"].iloc[-1]) + step > now else out


class SACSignal:
    """Модель выбранного профиля и рынка; меняется на ходу, файл модели перечитывается."""

    def __init__(self) -> None:
        self.loaded = False
        self._model: Any = None
        self._meta: Dict[str, Any] = {}
        self._path = ""
        self._mtime = 0.0
        self._judged: Dict[str, int] = {}  # монета → последнее решение по её сделке
        # Поставляет бот: свечи монеты в этом цикле.
        self.candles_provider: Callable[[str], Optional[pd.DataFrame]] = (
            lambda symbol: None
        )
        self.reload_if_updated()

    # ── допуск ────────────────────────────────────────────────────────────────

    @property
    def stage(self) -> str:
        """Стадия файла модели в реестре (`unregistered`, если не внесён)."""
        from bitbot.ml.model_registry import ModelRegistry, default_registry_path

        path = sac_model_path()
        return ModelRegistry(default_registry_path(path)).stage_of_path(path)

    @property
    def approved(self) -> bool:
        """Допущена ли модель к сделкам в текущем режиме (Paper/Live)."""
        if not getattr(Config, "SAC_REQUIRE_APPROVAL", True):
            return True
        from bitbot.ml.model_registry import EXECUTABLE

        return self.stage in EXECUTABLE["paper" if Config.PAPER_TRADING else "live"]

    @property
    def tradable(self) -> bool:
        """Модель загружена И допущена: только такая может решать."""
        return bool(self.loaded and self.approved)

    @property
    def model_id(self) -> str:
        """Какая именно модель отвечает: после переобучения счёт против AI начинается заново."""
        if not self.loaded:
            return ""
        return f"{os.path.basename(self._path)}:{int(self._mtime)}"

    @property
    def stop(self) -> float:
        """Стоп-лосс, с которым модель училась (доля цены входа)."""
        return float(self._meta.get("stop") or 0.05)

    # ── файл модели ───────────────────────────────────────────────────────────

    def reload_if_updated(self) -> bool:
        """Держит в памяти модель выбранного профиля и её последнюю версию."""
        from bitbot.ml.train_sac import meta_path, read_meta

        path = sac_model_path()
        try:
            mtime = max(os.path.getmtime(path), os.path.getmtime(meta_path(path)))
        except OSError:
            mtime = 0.0
        if path == self._path and mtime == self._mtime:
            return False
        # Сменили профиль или файл: чужая модель не решает, даже если своей ещё нет.
        self._path, self._mtime = path, mtime
        self._model, self._meta, self.loaded = None, {}, False
        meta = read_meta(path)
        if not mtime or meta is None:
            logger.warning(
                "Модель SAC не обучена или от прежнего движка (%s). Обучите её в "
                "приложении: Обучение → Нейросеть SAC",
                path,
            )
            return False
        try:
            self._model = Ensemble.load(path)
        except Exception as exc:
            logger.warning("Модель SAC не прочиталась (%s): %s", path, exc)
            return False
        self._meta, self.loaded = meta, True
        logger.info("Модель SAC загружена: %s", path)
        return True

    # ── решение ───────────────────────────────────────────────────────────────

    def target(
        self,
        symbol: str,
        funding: float = 0.0,
        position: Optional[Mapping[str, Any]] = None,
    ) -> Optional[float]:
        """Сколько держать: доля −1…+1; None — модели или свечей нет.

        :param position: открытая позиция бота; None — позиции нет.
        """
        if not self.loaded:
            return None
        try:
            df = self.candles_provider(symbol)
            if df is None or len(df) < WARMUP + 6:
                return None
            tail = self._decision_tail(symbol, df, position)
            if tail is None:
                return None
            btc = df if symbol == BTC else self.candles_provider(BTC)
            if btc is None or len(btc) < WARMUP + 6:
                return None  # без рынка сеть видела бы не то, чему училась
            price = closed_candles(btc).drop_duplicates("timestamp")
            tail = tail.assign(
                btc_close=tail["timestamp"]
                .map(price.set_index("timestamp")["close"])
                .ffill()
                .to_numpy(),
                funding_rate=funding if self._meta["market"] != "spot" else 0.0,
            )
            row = build_features(tail).iloc[-1]
            stats = self._meta["stats"]
            z = [
                (row[n] - stats[n]["mean"]) / (stats[n]["std"] or 1.0)
                for n in row.index
            ]
            own = self._own_position(position, tail)
            obs = np.concatenate([np.array(z, np.float32), own]).astype(np.float32)
            low = 0.0 if self._meta["market"] == "spot" else -1.0
            return float(np.clip(self._model(obs)[0], low, 1.0))
        except Exception as exc:  # сбой расчёта — нет мнения, а не сбой цикла
            logger.error("SAC: расчёт по %s не удался: %s", symbol, exc, exc_info=True)
            return None

    def _decision_tail(
        self,
        symbol: str,
        df: pd.DataFrame,
        position: Optional[Mapping[str, Any]],
    ) -> Optional[pd.DataFrame]:
        """Свечи по последнюю, на которой принимается решение (раз в `DECIDE_EVERY`).

        Открытую сделку пересматриваем один раз на решение: повтор на тех же свечах, но уже
        с уменьшенной позицией — вопрос, которого в обучении не было.
        """
        from bitbot.ml.sac_env import decision_candles

        candles = closed_candles(df)
        ts = candles["timestamp"].to_numpy(np.int64)
        marks = np.flatnonzero(decision_candles(ts))
        if not len(marks):
            return None
        last = int(marks[-1])
        if position is not None:
            step = int(np.median(np.diff(ts)))
            made_at = int(ts[last]) + step
            opened = float(position.get("opened_at") or 0.0) * 1000
            if opened >= made_at or self._judged.get(symbol) == made_at:
                return None
            self._judged[symbol] = made_at
        return candles.iloc[: last + 1].tail(MIN_TAIL)

    @staticmethod
    def _own_position(
        position: Optional[Mapping[str, Any]], candles: pd.DataFrame
    ) -> np.ndarray:
        if not position:
            return position_features(0.0, 0.0, 0.0)
        side = 1.0 if position.get("side", "buy") == "buy" else -1.0
        price = float(candles["close"].iloc[-1])
        entry = float(position.get("entry") or price)
        step = float(candles["timestamp"].diff().median()) / 1000
        now = float(candles["timestamp"].iloc[-1]) / 1000 + step
        opened = float(position.get("opened_at") or 0.0)
        age = max(0.0, (now - opened) / step) if opened and step else 0.0
        return position_features(
            side * held_share(position), side * (price / entry - 1.0), age
        )

    def get_signal(self, snap: Dict[str, Any], balance: float = 0.0) -> Dict[str, Any]:
        """Открывать ли сделку по монете: {action, confidence, size}; confidence = доля."""
        symbol = str(snap.get("symbol", ""))
        ctx = snap.get("market_context") or {}
        t = self.target(symbol, float(ctx.get("funding_rate") or 0.0))
        if not t:
            return {**_HOLD, "symbol": symbol}
        return {
            "symbol": symbol,
            "action": "buy" if t > 0 else "sell",
            "confidence": round(abs(t), 3),
            "size": round(abs(t), 3),
            "source": "sac",
        }


def held_share(position: Mapping[str, Any]) -> float:
    """Какая часть полной сделки держится сейчас: 1 — вся, 0.4 — уменьшена."""
    full = float(position.get("sac_full_qty") or 0.0)
    return min(1.0, float(position.get("qty") or 0.0) / full) if full > 0 else 1.0


def keep_fraction(position: Mapping[str, Any], target: float) -> float:
    """Какую долю позиции оставить: 1 — не трогать, 0 — закрыть.

    Доливать бот не умеет, поэтому «держать больше» — это «не трогать». Мелкие поправки
    не делаются — те же правила, что в обучении (`sac_env.apply_band`).
    """
    from bitbot.ml.sac_env import apply_band

    side = 1.0 if position.get("side", "buy") == "buy" else -1.0
    now = held_share(position)
    new = side * apply_band(side * now, target)
    if new <= 0:
        return 0.0
    return min(1.0, new / now)
