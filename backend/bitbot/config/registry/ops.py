"""Настройки эксплуатации: мониторинг, логи, сервер.
"""

from __future__ import annotations

import logging
from typing import Tuple

from bitbot.config.registry.model import (
    _G_MON,
    _G_OPS,
    _G_SERVER,
    Setting,
    _hot,
    _hours_ok,
    _live,
    _opts,
    _rc,
)

logger = logging.getLogger(__name__)


def _switch(key: str, label: str, hint: str, default: bool = True) -> Setting:
    """Выключатель из flags.SWITCHES: бот подхватывает за пару секунд."""
    return Setting(key, _G_OPS, label, "bool", default, hint=hint, **_hot(key))


SETTINGS: Tuple[Setting, ...] = (
    Setting(
        "AUTO_RESUME",
        _G_OPS,
        "Продолжать после сбоя",
        "bool",
        False,
        hint="Бот упал и поднялся сам: включено — торгует дальше, выключено — ждёт кнопки "
        "«Запустить». Упал больше трёх раз за час — ждёт в любом случае. После "
        "включения компьютера или сервера бот ждёт кнопки всегда.",
        **_hot("AUTO_RESUME"),
    ),
    _switch(
        "DATA_QUALITY_GATE",
        "Нет сделок по плохим данным",
        "Свечи монеты устарели, битые или с дырами — по ней не входим.",
    ),
    _switch(
        "DB_BACKUP_ENABLED",
        "Копия базы сделок",
        "Проверенная копия раз в сутки и при запуске бота, хранятся последние 7.",
    ),
    _switch(
        "WS_SHADOW_ENABLED",
        "Второй поток цен",
        "Живой поток Bybit рядом с обычными запросами: сверяет цены. На сделки не влияет.",
    ),
    _switch(
        "RISK_GATE_SHADOW",
        "Вторая проверка риска",
        "Пишет в журнал, пропустил бы сделку единый контроль риска. Сделки не блокирует.",
    ),
    _switch(
        "AI_SANITIZE_PROMPT",
        "Очистка новостей для AI",
        "Убирает из заголовков скрытые команды, чтобы новость не управляла AI.",
    ),
    _switch(
        "AI_STRICT_VALIDATION",
        "Строгая проверка ответов AI",
        "Ответ с выдуманной ценой или стопом не с той стороны отбрасывается.",
    ),
    _switch(
        "AI_RAG_CONTEXT",
        "Память решений для AI",
        "В запрос к AI добавляется, чем кончились похожие решения бота.",
        default=False,
    ),
    _switch(
        "FUNDING_IN_PNL",
        "Плата за удержание в итоге сделки",
        "Выплаты funding по фьючерсам входят в результат сделки.",
    ),
    Setting(
        "TELEGRAM_NOTIFY",
        _G_MON,
        "Присылать уведомления",
        "bool",
        True,
        hint="Выключено — бот не пишет в Telegram совсем, тревоги тоже. Остаются вход, "
        "приглашения и вопрос о сделке, если вы подтверждаете сделки вручную.",
        **_hot("TELEGRAM_NOTIFY"),
    ),
    Setting(
        "QUIET_HOURS",
        _G_MON,
        "Тихие часы уведомлений (UTC)",
        "str",
        "",
        hint="В эти часы приходят только критичные: бот не отвечает, просадка, "
        "дневной лимит, всплеск волатильности. Например 15-0. Пусто — без тишины.",
        check=lambda v: (
            None if v == "" or _hours_ok(v) else "Формат: 15-0, часы от 0 до 23."
        ),
        **_rc("set_quiet_hours", "get_quiet_hours"),
    ),
    Setting(
        "SILENT_DEATH_HOURS",
        _G_MON,
        "Тревога «бот молчит» через",
        "float",
        6.0,
        min=0.5,
        max=48,
        step=0.5,
        unit="ч",
        **_live("SILENT_DEATH_HOURS"),
    ),
    Setting(
        "REGIME_CACHE_TTL",
        _G_MON,
        "Кэш режима рынка",
        "int",
        300,
        min=30,
        max=3600,
        unit="с",
    ),
    Setting(
        "LOG_LEVEL",
        _G_MON,
        "Подробность логов",
        "choice",
        "INFO",
        options=_opts("DEBUG", "INFO", "WARNING", "ERROR"),
    ),
    Setting("JSON_LOGS", _G_MON, "Логи в формате JSON", "bool", False),
    Setting(
        "REDIS_URL",
        _G_SERVER,
        "Адрес Redis",
        "str",
        "redis://localhost:6379/0",
        readonly=True,
        hint="Задаёт лаунчер или сервер: настройки сами хранятся в Redis.",
    ),
    Setting(
        "HEALTH_PORT",
        _G_SERVER,
        "Порт health-сервера",
        "int",
        8081,
        readonly=True,
        hint="Задаётся в docker-compose.",
    ),
    Setting(
        "WEBAPP_URL",
        _G_SERVER,
        "Адрес приложения для Telegram",
        "str",
        "",
        hint="Кнопка «Открыть терминал» в боте: https://<домен>/app/. "
        "Только https — так требует Telegram.",
        check=lambda v: (
            None
            if not v or str(v).startswith("https://")
            else "Только https-адрес (требование Telegram)."
        ),
    ),
)
