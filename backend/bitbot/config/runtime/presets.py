"""Пресеты и справочники настроек: риск, профили монет, допустимые значения, правила подтверждения.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from bitbot.config import ai_providers

logger = logging.getLogger(__name__)


_AI_PROVIDERS = frozenset({"auto", *ai_providers.BY_ID})


_LEVERAGE_MODES = frozenset({"fixed", "volatility", "full"})


# Время на решение по сделке. Дольше 2 минут ждать нельзя: цена уходит,
# и сигнал устаревает.
CONFIRM_TIMEOUT_MIN = 10


CONFIRM_TIMEOUT_MAX = 120


def confirm_policy(timeout: Any, on_timeout: Any) -> "tuple[int, str]":
    """(секунд на решение, что без ответа: execute | skip).

    Старое «0» (ручной режим: ждать ответа до часа) читается как потолок
    и пропуск без ответа.
    """
    try:
        sec = int(timeout) if isinstance(timeout, (int, str)) else 60
    except ValueError:
        sec = 60
    if sec == 0:
        return CONFIRM_TIMEOUT_MAX, "skip"
    sec = max(CONFIRM_TIMEOUT_MIN, min(sec, CONFIRM_TIMEOUT_MAX))
    return sec, on_timeout if on_timeout in ("execute", "skip") else "execute"


_MARKET_TYPES = frozenset({"spot", "linear"})


def _hour_in(hours: str, hour: int) -> Optional[bool]:
    """Попадает ли час в диапазон «HH-HH» (с переносом через полночь: «22-6»).

    None — диапазон пустой или в неверном формате.
    """
    try:
        start, end = (int(x) for x in hours.split("-"))
    except (ValueError, AttributeError):
        return None
    if not (0 <= start <= 23 and 0 <= end <= 23 and start != end):
        return None
    return start <= hour < end if start < end else hour >= start or hour < end


# Пресеты риска — одно определение для Telegram (/risk) и приложения
# (GET /api/risk/presets). Ключи — как в настройках (settings_registry): приложение
# пишет их обычным PATCH /api/config, Telegram — через apply_risk_preset.
RISK_PRESETS: Dict[str, Dict[str, Any]] = {
    "conservative": {
        "MAX_POSITIONS": 2,
        "RISK_PER_TRADE": 0.01,
        "DRAWDOWN_SCALE_ENABLED": True,
        "LEVERAGE_MODE": "fixed",
    },
    "moderate": {
        "MAX_POSITIONS": 3,
        "RISK_PER_TRADE": 0.02,
        "DRAWDOWN_SCALE_ENABLED": True,
        "LEVERAGE_MODE": "volatility",
    },
    "aggressive": {
        "MAX_POSITIONS": 5,
        "RISK_PER_TRADE": 0.04,
        "DRAWDOWN_SCALE_ENABLED": False,
        "LEVERAGE_MODE": "full",
    },
}


# Классификатор bluechip монет. Используется для разделения сканов:
# bluechip-сезон: из топа берём только монеты из этого набора
# altcoin-сезон: из топа исключаем все монеты из этого набора
BLUECHIP_BASES: frozenset[str] = frozenset(
    {
        "BTC",
        "ETH",
        "SOL",
        "XRP",
        "BNB",
        "ADA",
        "AVAX",
        "LINK",
        "DOT",
        "LTC",
        "UNI",
        "ATOM",
        "NEAR",
        "APT",
    }
)


_MARKET_PROFILES = {
    "bluechip": {
        "label": "🔵 Блючипы",
        "scan_top_n": 20,
        "train_top_n": 20,
        # 20 крупнейших по капитализации (market/coin_classes). Если такая монета ходит
        # больше 15% за сутки, стоп 5% стоит внутри обычного шума: день пропускаем.
        "min_volume_usdt": 1_000_000,
        "max_volume_usdt": 0,
        "min_range": 0,
        "max_range": 15,
        "risk_per_trade": 0.02,
        "timeframe": "15m",
        "trading_interval": 900,  # раз в 15 мин = 96 AI запросов/день
        "model_path": "models/sac_model.zip",
        "sl_percent": 0.05,  # SL 5%
        "tp_multiplier": 2.0,  # TP = 10% (консервативно)
    },
    "altcoin": {
        "label": "🟡 Альткоины",
        "scan_top_n": 100,
        "train_top_n": 100,
        # Всё, что не блючип и не мем. Ниже $1 млн оборота спред в полтора раза шире.
        "min_volume_usdt": 1_000_000,
        "max_volume_usdt": 0,
        "min_range": 0,
        "max_range": 30,
        "risk_per_trade": 0.01,
        "timeframe": "5m",
        "trading_interval": 300,  # раз в 5 мин = 288 AI запросов/день
        "model_path": "models/sac_model_altcoin.zip",
        "sl_percent": 0.04,  # SL 4%
        "tp_multiplier": 4.0,  # TP = 16% (ловим большие альт-движения)
    },
    "meme": {
        "label": "🚀 Мемкоины",
        # Мем — это категория монеты, а не размах: спокойный DOGE тоже здесь. Ходят они
        # сильно, поэтому предел широкий; выше — памп уже случился, вход поздний.
        "scan_top_n": 50,
        "train_top_n": 50,
        "min_volume_usdt": 500_000,
        "max_volume_usdt": 0,
        "min_range": 0,
        "max_range": 60,
        "risk_per_trade": 0.005,
        "timeframe": "3m",
        "trading_interval": 90,  # раз в 90 сек — быстрый цикл на коротком ТФ
        "model_path": "models/sac_model_meme.zip",
        "sl_percent": 0.12,  # SL 12% — широкий стоп для волатильных монет
        "tp_multiplier": 6.0,  # TP = 72% (6×SL — ловим памп)
    },
}


MAX_COINS = 200


@dataclass(frozen=True)
class CoinPick:
    """Какие монеты берёт профиль: самые оборотистые из тех, что проходят пределы.

    Оборот — $ за сутки, движение — % между низом и верхом суток; 0 — без предела.
    """

    n: int
    min_volume: float = 0.0
    max_volume: float = 0.0
    min_range: float = 0.0
    max_range: float = 0.0

    def fits(self, volume: float, range_pct: float) -> bool:
        if volume <= 0 or volume < self.min_volume:
            return False
        if self.max_volume and volume > self.max_volume:
            return False
        if range_pct <= 0 and (self.min_range or self.max_range):
            return False  # биржа не дала границ суток, а предел задан
        return range_pct >= self.min_range and not (
            self.max_range and range_pct > self.max_range
        )

    def changed(self, changes: Dict[str, Any]) -> "CoinPick":
        """Отбор с правками; ValueError — почему так нельзя, словами."""
        values: Dict[str, Any] = asdict(self)
        for k, v in changes.items():
            if k not in values:
                raise ValueError(f"Неизвестная настройка: {k}.")
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError("Нужно число.")
            if not math.isfinite(v) or v < 0:
                raise ValueError("Число не может быть меньше нуля.")
            values[k] = float(v)
        if values["n"] != int(values["n"]) or not 1 <= values["n"] <= MAX_COINS:
            raise ValueError(f"Число монет — от 1 до {MAX_COINS}.")
        values["n"] = int(values["n"])
        for what, kind in (("Оборот", "volume"), ("Движение", "range")):
            low, high = values[f"min_{kind}"], values[f"max_{kind}"]
            if high and low >= high:
                raise ValueError(f"{what}: «от» должно быть меньше «до».")
        return CoinPick(**values)


def default_pick(profile: str) -> Optional[CoinPick]:
    cfg = _MARKET_PROFILES.get(profile)
    if cfg is None:
        return None
    return CoinPick(
        int(str(cfg["scan_top_n"])),
        float(str(cfg["min_volume_usdt"])),
        float(str(cfg["max_volume_usdt"])),
        float(str(cfg["min_range"])),
        float(str(cfg["max_range"])),
    )


# Настройки стратегий по профилю монет: стратегия одна, профиль меняет её числа.
# Стратегия берёт значение через BaseStrategy.param(); профиль без значения — её умолчание.
# Новые числа по профилям — только по бэктесту (сейчас значения прежние); копии стратегий
# под профиль (`*_meme` и т. п.) и словари профилей внутри стратегий запрещены тестом
# tests/strategies/test_profile_params.py.
STRATEGY_PARAMS: Dict[str, Dict[str, Dict[str, float]]] = {
    # Всплеск объёма: у блючипов уже 2× — нетипично (новость, институционал), у альтов
    # больше случайного шума, у мемов фоновый шум объёма велик — памп виден лишь при кратном.
    "volume_spike": {"spike": {"bluechip": 2.0, "altcoin": 3.0, "meme": 5.0}},
    # Скальпинг: «высокий объём» — во сколько раз выше среднего (пока одинаково везде).
    "scalping": {"high_volume": {"bluechip": 1.5, "altcoin": 1.5, "meme": 1.5}},
    # Прорыв: пробой 20-свечного уровня считается сильным при объёме выше этого.
    "breakout": {"high_volume": {"bluechip": 1.8, "altcoin": 1.8, "meme": 1.8}},
    # Выход из пампа: насколько цена уже выросла от недавнего минимума.
    "pump_exit": {
        "strong_pump": {"bluechip": 0.05, "altcoin": 0.05, "meme": 0.05},
        "weak_pump": {"bluechip": 0.03, "altcoin": 0.03, "meme": 0.03},
    },
    # Импульс за 3 свечи: сильный (рост/падение, объём) и слабый вход в продолжение.
    "momentum_burst": {
        "strong_move": {"bluechip": 0.04, "altcoin": 0.04, "meme": 0.04},
        "strong_volume": {"bluechip": 2.0, "altcoin": 2.0, "meme": 2.0},
        "weak_move": {"bluechip": 0.02, "altcoin": 0.02, "meme": 0.02},
        "weak_volume": {"bluechip": 1.5, "altcoin": 1.5, "meme": 1.5},
    },
}


_VALID_MODES = {"ai", "local", "hybrid", "dqn"}
