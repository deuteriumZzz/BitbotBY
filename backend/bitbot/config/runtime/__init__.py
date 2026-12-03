"""Runtime-конфигурация поверх Redis.

Позволяет менять настройки бота без перезапуска контейнера.
Все значения хранятся в Redis и переопределяют умолчания Config.

Пакет разложен по группам цепочкой классов (каждый видит методы нижних):
base → trading → risk → models → market → RuntimeConfig. Ключи Redis — keys.py,
пресеты и справочники — presets.py, текущий выбор (профиль, рынок, окружение
дочерних процессов) — active.py.
"""

from __future__ import annotations

import logging
from typing import Iterable

from bitbot.config import keys
from bitbot.config.runtime.active import (  # noqa: F401 — публичный API пакета
    active_market_type,
    active_profile,
    child_env,
    sac_model_path,
    set_active_market_type,
    set_active_profile,
    train_env,
)
from bitbot.config.runtime.market import MarketSettings
from bitbot.config.runtime.presets import (  # noqa: F401 — публичный API пакета
    _MARKET_PROFILES,
    BLUECHIP_BASES,
    CONFIRM_TIMEOUT_MAX,
    CONFIRM_TIMEOUT_MIN,
    RISK_PRESETS,
    STRATEGY_PARAMS,
    confirm_policy,
)

logger = logging.getLogger(__name__)


class RuntimeConfig(MarketSettings):
    """
    Обёртка над Redis для хранения изменяемых во время работы настроек.

    Fallback: если ключ в Redis отсутствует, возвращает значение из Config.
    """

    # ── Startup ───────────────────────────────────────────────────────────────
    _ALL_KEYS = (
        keys.MODE,
        keys.COIN_PICKS,
        keys.AUTO_EXECUTE,
        keys.LOCAL_FALLBACK,
        keys.PAPER_GUARDS_OFF,
        keys.FORCED_SYMBOLS,
        keys.EXCLUDED_SYMBOLS,
        keys.DISABLED_STRATEGIES,
        keys.TRADING_HOURS,
        keys.MAX_POSITIONS,
        keys.RISK_PER_TRADE,
        keys.DRAWDOWN_SCALE_ENABLED,
        keys.TRAIN_TOP_N,
        keys.AI_PROVIDER,
        keys.MARKET_TYPE,
        keys.LEVERAGE_MODE,
        keys.LEVERAGE_TARGET_RISK,
        keys.LEVERAGE_DD_THRESHOLD,
        keys.DRAWDOWN_CONFIRM_CYCLES,
        keys.MARKET_PROFILE,
        keys.TIMEFRAME,
        keys.SL_PERCENT,
        keys.TP_MULTIPLIER,
        keys.TRADING_INTERVAL,
        keys.SIGNAL_CONFIDENCE_LIVE,
        keys.SIGNAL_CONFIDENCE_PAPER,
        keys.CONFIRM_TIMEOUT,
        keys.CONFIRM_ON_TIMEOUT,
        keys.CHRONOS_FILTER,
        keys.FORECASTER,
        keys.SEASON_SWITCH_MODE,
        keys.QUIET_HOURS,
        keys.AI_CHAIN,
    )
    # Сброс их не трогает: доля счёта по умолчанию 100% — в Live это деньги; Testnet
    # привязан к ключу биржи, адрес приложения — к доступу с телефона.
    KEPT_ON_RESET = frozenset({"LIVE_CAPITAL_SHARE", "TESTNET", "WEBAPP_URL"})

    def reset_to_defaults(self, experimental: Iterable[str]) -> None:
        """Сбрасывает все Runtime-настройки к значениям по умолчанию.

        Кнопка «Сбросить всё» в приложении. `experimental` — имена
        экспериментальных стратегий: после сброса они снова выключены.
        Настройки «после перезапуска» лежат в CONFIG_OVERRIDES — бот вернёт их при старте.
        """
        from bitbot.config.registry import BY_KEY, HOT_KEYS  # noqa: PLC0415

        hot = (f"{keys.HOT_PREFIX}{k}" for k in HOT_KEYS if k not in self.KEPT_ON_RESET)
        alerts = (
            f"{prefix}{name}"
            for prefix in (keys.ALERT_ENABLED_PREFIX, keys.ALERT_COOLDOWN_PREFIX)
            for name in self._ALERT_DEFAULTS
        )
        try:
            r = self._r.redis_client
            r.delete(*self._ALL_KEYS, keys.EXPERIMENTAL_STRATEGIES_SEEN, *hot, *alerts)
            for k in BY_KEY.keys() - self.KEPT_ON_RESET:
                r.hdel(keys.CONFIG_OVERRIDES, k)
            logger.info("RuntimeConfig: сброс к умолчаниям выполнен")
        except Exception as e:
            logger.warning("RuntimeConfig reset failed: %s", e)
            return
        # Без профиля бот до перезапуска не знал бы, какие монеты брать.
        self.ensure_default_market_profile()
        self.ensure_experimental_disabled(experimental)

    # ── Summary ───────────────────────────────────────────────────────────────
    def summary(self) -> dict:
        return {
            "mode": self.get_mode(),
            "scan_top_n": self.get_scan_top_n(),
            "paused": self.is_paused(),
            "auto_execute": self.get_auto_execute(),
            "forced_symbols": sorted(self.get_forced_symbols()),
            "excluded_symbols": sorted(self.get_excluded_symbols()),
        }
