"""
Общие доменные типы торгового бота.

Использование TypedDict вместо Dict[str, Any] для _monitored делает
схему позиции явной и проверяемой mypy. Поля Required позволяют поймать
отсутствующие поля в точке создания, а не во время выполнения SL/TP логики.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from typing_extensions import Required, TypedDict


class PositionRecord(TypedDict, total=False):
    """
    Одна открытая позиция в TradingBot._monitored.

    Все поля опциональны (total=False) кроме структурного минимума —
    qty, side, entry — которые Required чтобы mypy ловил неполные
    словари позиций во время компиляции, а не KeyError в рантайме.
    """

    # Identity
    trade_id: Optional[int]  # None когда позиция восстановлена после краша

    # Structural — Required: неполные словари — ошибка типа, а не KeyError
    qty: Required[float]
    side: Required[str]  # "buy" | "sell"
    entry: Required[float]

    # Уровни риска при открытии; 0.0 = "не задано" (восстановленные позиции)
    stop_loss: float
    take_profit: float

    # Состояние трейлинг-стопа: ATR при входе — шаг; peak отслеживает максимум
    atr: float
    peak_price: float

    # Снэпшот сохраняется при закрытии для буфера опыта SAC
    snap: Optional[Dict[str, Any]]
    # Профиль монет и рынок на момент входа — чей это опыт
    profile: str
    market_type: str

    # Записывается при открытии для атрибуции PnL и диагностики сайзинга
    balance_at_entry: float

    # Плечо при открытии. Paper: залог qty·entry/lev списан при открытии и
    # возвращается при закрытии вместе с P&L. Нет поля (старые записи, спот) — 1.
    lev: float

    # ID условных ордеров на бирже — отменяются при закрытии ботом
    # чтобы предотвратить двойное исполнение.
    exchange_sl_id: Optional[str]
    exchange_tp_id: Optional[str]

    trailing: bool  # False — трейлинг для этой сделки выключен

    # {"regime"|"funding": было ли против позиции уже при входе}. То, что было,
    # её не закрывает, пока не пройдёт и не появится снова.
    against_at_entry: Dict[str, bool]

    # Объём, который нейросеть считает полной сделкой (долей 1.0). Есть только у сделок,
    # которые открыла она: по нему видно, какая часть ещё держится.
    sac_full_qty: float

    # УЛУЧШЕНИЕ 3: флаг частичного тейк-профита — True после первого закрытия 50%
    partial_tp_triggered: bool

    # Идентификатор решения в Decision Ledger: по нему к исходу сделки привязываются
    # сигналы, объяснение и контекст (RAG, Meta-Model, аудит решения)
    decision_id: Optional[str]

    # Почему открыта: стратегия, уверенность и объяснение AI/стратегии
    strategy: str
    confidence: float
    reasoning: str
    # Время открытия (unix, с) — приложение заливает график только с этого момента
    opened_at: Optional[float]
    # Шаги решения по узлам конвейера (backend/bitbot/domain/decision/trace.py)
    trace: List[Dict[str, Any]]


# Сделки по постам доверенных Telegram-каналов: strategy = "tg:<канал>".
# Метка живёт в БД и в сохранённых позициях — переживает перезапуск.
TRUSTED_PREFIX = "tg:"


def is_trusted(pos: Any) -> bool:
    """Позиция по доверенному каналу: её закрывают только SL, TP и трейлинг."""
    return bool(pos) and str(pos.get("strategy") or "").startswith(TRUSTED_PREFIX)


def is_sac_trade(pos: Any) -> bool:
    """Сделку открыла нейросеть (сама или вместе с AI) — она её и ведёт."""
    return float((pos or {}).get("sac_full_qty") or 0.0) > 0.0
