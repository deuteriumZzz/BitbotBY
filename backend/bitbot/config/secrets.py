"""
Зашифрованное хранилище ключей API, которые пользователь вводит в приложении.

- Файл `data/secrets.enc.json`, каждое значение зашифровано Fernet.
  Мастер-ключ — env `BITBOT_SECRETS_KEY` (вне файла и вне Redis); без него
  хранилище выключено. Сгенерировать:
  python -c "from cryptography.fernet import Fernet; \
  print(Fernet.generate_key().decode())"
- Наружу (API) значения не отдаются никогда: только «задан» и последние 4
  символа, а у паролей и PIN — даже их нет.
- Бот при старте подставляет сохранённые значения в Config и os.environ
  (`apply_secrets`): ключи сервисов берутся только из приложения.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, unquote

from bitbot.config import ai_providers

logger = logging.getLogger(__name__)
audit = logging.getLogger("audit")

# httpx пишет полный URL запроса на INFO, а у Telegram токен — часть URL.
logging.getLogger("httpx").setLevel(logging.WARNING)

DEFAULT_PATH = os.path.join("data", "secrets.enc.json")
MAX_VALUE_LEN = 4096


@dataclass(frozen=True)
class Field:
    env: str
    label: str
    secret: bool = True
    optional: bool = False
    min_len: int = 16
    show_last4: bool = True
    hint: str = ""  # подсказка под названием поля: формат, где взять, предупреждения
    placeholder: str = ""


@dataclass(frozen=True)
class Service:
    id: str
    name: str
    group: str
    fields: Tuple[Field, ...]
    model_env: Optional[str] = None
    validator: Optional[str] = None


def _key(env: str, label: str = "API Key", **kw: Any) -> Field:
    return Field(env, label, **kw)


def _ai_service(p: ai_providers.Provider) -> Service:
    """Карточка ключа AI-провайдера — из каталога bitbot.config.ai_providers.

    Модель выбирается в разделе «AI» приложения, поэтому поля модели здесь нет.
    """
    fields: List[Field] = []
    if p.key_env:
        fields.append(_key(p.key_env, optional=p.key_optional))
    if p.url_env:
        fields.append(
            Field(
                p.url_env,
                p.url_label,
                secret=False,
                optional=p.key_optional,  # у Ollama есть адрес по умолчанию
                min_len=8,
            )
        )
    return Service(p.id, p.name, "AI-модели", tuple(fields), validator=p.id)


_AI_SERVICES: Tuple[Service, ...] = tuple(
    _ai_service(p) for p in ai_providers.PROVIDERS
)


SERVICES: Tuple[Service, ...] = (
    Service(
        "bybit",
        "Bybit",
        "Биржа",
        (_key("BYBIT_API_KEY"), _key("BYBIT_API_SECRET", "API Secret")),
        validator="bybit",
    ),
    *_AI_SERVICES,
    Service(
        "telegram",
        "Telegram-бот",
        "Уведомления",
        (
            _key("TELEGRAM_BOT_TOKEN", "Токен бота", min_len=30),
            Field("TELEGRAM_CHAT_ID", "Ваш chat_id", secret=False, min_len=1),
        ),
        validator="telegram",
    ),
    Service(
        "news",
        "NewsAPI",
        "Данные и соцсети",
        (_key("NEWS_API_KEY"),),
        validator="newsapi",
    ),
    Service(
        "finnhub",
        "Finnhub",
        "Данные и соцсети",
        (_key("FINNHUB_API_KEY"),),
        validator="finnhub",
    ),
    Service("glassnode", "Glassnode", "Данные и соцсети", (_key("GLASSNODE_API_KEY"),)),
    Service(
        "reddit",
        "Reddit",
        "Данные и соцсети",
        (
            Field("REDDIT_CLIENT_ID", "Client ID", secret=False, min_len=1),
            _key("REDDIT_CLIENT_SECRET", "Client Secret", min_len=20),
            Field(
                "REDDIT_USER_AGENT",
                "User-Agent",
                secret=False,
                optional=True,
                min_len=1,
            ),
        ),
    ),
    Service(
        "twitter",
        "Twitter / X",
        "Данные и соцсети",
        (
            _key(
                "TWITTER_BEARER_TOKEN",
                "Официальный API (Bearer Token)",
                optional=True,
                hint=(
                    "Платный тариф X API (около $100 в месяц). Если он задан, "
                    "аккаунты X не используются."
                ),
            ),
            _key(
                "TWSCRAPE_ACCOUNTS",
                "Аккаунты без официального API (бесплатно)",
                optional=True,
                min_len=7,
                show_last4=False,
                hint=(
                    "По одной записи на аккаунт: логин:пароль:почта:пароль_от_почты; "
                    "несколько записей — через запятую. Почта и её пароль нужны, "
                    "чтобы библиотека сама прочитала код подтверждения при входе "
                    "в X. Берите отдельные аккаунты, не основной: это обход правил "
                    "X, аккаунты могут заблокировать. Двоеточие и запятая внутри "
                    "пароля ломают формат."
                ),
                placeholder="логин:пароль:почта:пароль_почты",
            ),
        ),
    ),
    Service(
        "telethon",
        "Памп-каналы Telegram",
        "Данные и соцсети",
        (
            Field("TELEGRAM_SENTIMENT_API_ID", "API ID", secret=False, min_len=1),
            _key("TELEGRAM_SENTIMENT_API_HASH", "API Hash", min_len=32),
            Field("TELEGRAM_SENTIMENT_PHONE", "Телефон", secret=False, min_len=8),
            # Сессия Telethon после входа по коду: даёт доступ к аккаунту, поэтому
            # хранится только здесь — не в файле и не в os.environ.
            _key(
                "TELEGRAM_SENTIMENT_SESSION",
                "Вход в Telegram",
                optional=True,
                min_len=100,
                show_last4=False,
            ),
        ),
        validator="telethon",
    ),
    Service(
        "pumpportal", "PumpPortal", "Данные и соцсети", (_key("PUMPPORTAL_API_KEY"),)
    ),
    Service(
        "server",
        "Пароли и PIN",
        "Сервер и доступ",
        (
            _key(
                "TRADING_MODE_PIN",
                "PIN для перехода в Live",
                optional=True,
                min_len=4,
                show_last4=False,
            ),
            _key(
                "REDIS_PASSWORD",
                "Пароль Redis",
                optional=True,
                min_len=12,
                show_last4=False,
            ),
            _key(
                "DASHBOARD_API_KEY",
                "API-ключ дашборда",
                optional=True,
                show_last4=False,
            ),
            _key(
                "ALERTMANAGER_WEBHOOK_SECRET",
                "Секрет вебхука Alertmanager",
                optional=True,
                show_last4=False,
            ),
        ),
    ),
)

BY_ID: Dict[str, Service] = {s.id: s for s in SERVICES}


class SecretsDisabled(RuntimeError):
    """BITBOT_SECRETS_KEY не задан — хранить ключи нечем."""


def _fernet() -> Any:
    key = os.getenv("BITBOT_SECRETS_KEY", "")
    if not key:
        raise SecretsDisabled
    from cryptography.fernet import Fernet  # noqa: PLC0415

    return Fernet(key.encode())


def enabled() -> bool:
    return bool(os.getenv("BITBOT_SECRETS_KEY"))


def _path() -> str:
    return os.getenv("SECRETS_PATH", DEFAULT_PATH)


def _load_raw() -> Dict[str, Any]:
    try:
        with open(_path(), encoding="utf-8") as f:
            raw = json.load(f)
    except FileNotFoundError:
        return {"items": {}, "meta": {}}
    raw.setdefault("items", {})
    raw.setdefault("meta", {})
    return raw


def _save_raw(raw: Dict[str, Any]) -> None:
    path = _path()
    folder = os.path.dirname(path) or "."
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".secrets.")
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_values() -> Dict[str, str]:
    """Расшифрованные значения {ENV: value}. Только для процесса бота и проверок."""
    f = _fernet()
    out: Dict[str, str] = {}
    for env, token in _load_raw()["items"].items():
        try:
            out[env] = f.decrypt(token.encode()).decode()
        except Exception:
            logger.error(
                "Secret %s cannot be decrypted — wrong BITBOT_SECRETS_KEY?", env
            )
    return out


# ── Аккаунты X для обхода официального API (twscrape) ─────────────────────────
# В хранилище это одна строка «логин:пароль:почта:пароль_почты,…». Приложение
# собирает её из отдельных полей; двоеточие, запятая и % внутри значений
# кодируются, так что любые пароли безопасны.

X_ENV = "TWSCRAPE_ACCOUNTS"
_X_SAFE = "@._-+"


def x_encode(part: str) -> str:
    return quote(part.strip(), safe=_X_SAFE)


def x_parse(raw: Optional[str]) -> List[Tuple[str, str, str, str]]:
    """Строка из хранилища или окружения → список (логин, пароль, почта, пароль_почты)."""
    out: List[Tuple[str, str, str, str]] = []
    for entry in (raw or "").split(","):
        p = entry.strip().split(":")
        if len(p) == 4 and all(p):
            out.append((unquote(p[0]), unquote(p[1]), unquote(p[2]), unquote(p[3])))
    return out


def _mask_email(email: str) -> str:
    name, _, host = email.partition("@")
    return f"{name[:1]}***@{host}" if host else "***"


def x_accounts_public(raw: Optional[str]) -> List[Dict[str, str]]:
    """Что можно показать в приложении: логин и спрятанная почта, без паролей."""
    return [{"login": a[0], "email": _mask_email(a[2])} for a in x_parse(raw)]


def _x_save(accounts: List[Tuple[str, str, str, str]], source: str) -> None:
    service = BY_ID["twitter"]
    raw = _load_raw()
    # Официальный API главнее аккаунтов: его проверенный статус не трогаем.
    official = bool(get_value("TWITTER_BEARER_TOKEN"))
    if accounts:
        value = ",".join(":".join(x_encode(p) for p in acc) for acc in accounts)
        meta = raw["meta"].get(service.id, {}) if official else {}
        save(
            service,
            {X_ENV: value},
            None,
            meta.get("status", "unchecked"),
            meta.get(
                "message",
                "Аккаунты сохранены. Бот войдёт в X при первом запросе — "
                "проверить заранее нельзя.",
            ),
            source,
        )
    else:
        raw["items"].pop(X_ENV, None)
        if not official:
            raw["meta"].pop(service.id, None)
        _save_raw(raw)
        audit.info("secret.deleted service=twitter field=%s source=%s", X_ENV, source)


def x_add_account(
    login: str, password: str, email: str, email_password: str, source: str
) -> None:
    """Добавляет аккаунт к уже сохранённым (или заменяет с тем же логином)."""
    accounts = [a for a in x_parse(get_value(X_ENV)) if a[0] != login.strip()]
    accounts.append((login.strip(), password, email.strip(), email_password))
    _x_save(accounts, source)


def x_remove_account(login: str, source: str) -> bool:
    accounts = x_parse(get_value(X_ENV))
    kept = [a for a in accounts if a[0] != login]
    if len(kept) == len(accounts):
        return False
    _x_save(kept, source)
    return True


# ── Вход Telethon (памп-каналы Telegram) ──────────────────────────────────────
# Код подтверждения вводится в приложении (backend/bitbot/adapters/sentiment/telegram_login.py),
# готовая StringSession попадает только сюда.

TG_SESSION_ENV = "TELEGRAM_SENTIMENT_SESSION"
TG_KEYS = (
    "TELEGRAM_SENTIMENT_API_ID",
    "TELEGRAM_SENTIMENT_API_HASH",
    "TELEGRAM_SENTIMENT_PHONE",
)


def tg_save_session(session: str, name: str, source: str) -> None:
    who = f" как {name}" if name else ""
    save(
        BY_ID["telethon"],
        {TG_SESSION_ENV: session},
        None,
        "ok",
        f"Вход выполнен{who}. Бот подключится к каналам в течение минуты.",
        source,
    )


# Ключи сервисов (биржа, AI, Telegram…) — только из зашифрованного хранилища:
# значение из окружения игнорируется. Секреты инфраструктуры (сервис
# «server»: ключ панели, пароль Redis, секрет вебхука, PIN) задаёт окружение
# compose/лаунчера, и они читаются оттуда, как раньше.
STORE_ONLY = frozenset(
    f.env for s in SERVICES if s.id != "server" for f in s.fields if f.secret
)


def get_value(env: str) -> Optional[str]:
    """Значение из хранилища; несекретные поля и секреты сервера — ещё и из окружения."""
    try:
        v = load_values().get(env)
    except SecretsDisabled:
        v = None
    if env in STORE_ONLY:
        return v or None
    return v or os.getenv(env) or None


def apply_secrets(config_cls: Any) -> List[str]:
    """При старте бота: значения из приложения → Config и os.environ."""
    try:
        values = load_values()
        models = _load_raw()["meta"].get("_models", {})
    except SecretsDisabled:
        values, models = {}, {}
    except Exception as e:
        logger.error("Secrets store unreadable: %s", e)
        values, models = {}, {}
    # Ключ сервиса, которого нет в хранилище, не берём из окружения:
    # убираем и из Config, и из os.environ (его читают модули и подпроцессы).
    ignored = []
    for env in sorted(STORE_ONLY - set(values) - {TG_SESSION_ENV}):
        if os.environ.pop(env, None) or getattr(config_cls, env, None):
            ignored.append(env)
        if hasattr(config_cls, env):
            setattr(config_cls, env, "")
    if ignored:
        logger.warning(
            "Ignored API keys from the environment (only the encrypted store is used; "
            "add them in the app): %s",
            ", ".join(ignored),
        )
    for env, value in {**values, **models}.items():
        if env == TG_SESSION_ENV:
            continue  # бот читает сессию прямо из хранилища
        os.environ[env] = value
        if hasattr(config_cls, env):
            setattr(config_cls, env, value)
    if values:
        logger.info("Applied %d API keys from the app", len(values))
    return sorted(values)


def public_view() -> List[Dict[str, Any]]:
    """Что можно показать в UI: без значений ключей."""
    raw = _load_raw()
    values = load_values()
    models = raw["meta"].get("_models", {})
    out = []
    for s in SERVICES:
        meta = raw["meta"].get(s.id, {})
        fields = []
        for fl in s.fields:
            if fl.env == TG_SESSION_ENV:
                continue  # вход показывает своя кнопка: signed_in ниже
            v = values.get(fl.env)
            fields.append(
                {
                    "env": fl.env,
                    "label": fl.label,
                    "secret": fl.secret,
                    "optional": fl.optional,
                    "hint": fl.hint,
                    "placeholder": fl.placeholder,
                    "set": v is not None,
                    "last4": v[-4:] if v and fl.secret and fl.show_last4 else None,
                    "value": v if v is not None and not fl.secret else None,
                }
            )
        any_set = any(f["set"] for f in fields)
        out.append(
            {
                "service": s.id,
                "name": s.name,
                "group": s.group,
                "fields": fields,
                "model": (
                    {"env": s.model_env, "value": models.get(s.model_env)}
                    if s.model_env
                    else None
                ),
                "status": meta.get("status", "unchecked" if any_set else "unset"),
                "message": meta.get("message", ""),
                "checked_at": meta.get("checked_at"),
                "facts": meta.get("facts"),
                **(
                    {
                        "accounts": x_accounts_public(
                            values.get(X_ENV) or os.getenv(X_ENV)
                        )
                    }
                    if s.id == "twitter"
                    else {}
                ),
                **(
                    {"signed_in": bool(values.get(TG_SESSION_ENV))}
                    if s.id == "telethon"
                    else {}
                ),
            }
        )
    return out


def check_input(service: Service, fields: Dict[str, Any]) -> Dict[str, str]:
    """Ошибки формы по полям (до сетевой проверки)."""
    errors: Dict[str, str] = {}
    by_env = {f.env: f for f in service.fields}
    for env, value in fields.items():
        fl = by_env.get(env)
        if fl is None:
            errors[env] = "Нет такого поля."
            continue
        if not isinstance(value, str) or not value.strip():
            errors[env] = "Пустое значение."
            continue
        value = value.strip()
        if len(value) > MAX_VALUE_LEN:
            errors[env] = "Слишком длинное значение."
        elif env in ("TELEGRAM_CHAT_ID", "TELEGRAM_SENTIMENT_API_ID"):
            if not value.lstrip("-").isdigit():
                errors[env] = f"{fl.label} — это число."
        elif env == "TWSCRAPE_ACCOUNTS":
            entries = [e for e in value.split(",") if e.strip()]
            if not entries or any(
                len([p for p in e.strip().split(":") if p]) != 4
                or e.strip().count(":") != 3
                for e in entries
            ):
                errors[env] = (
                    "Каждая запись — четыре части через двоеточие: "
                    "логин:пароль:почта:пароль_почты. Несколько записей — "
                    "через запятую."
                )
        elif env == "TELEGRAM_SENTIMENT_PHONE":
            if not (value.startswith("+") and value[1:].isdigit() and len(value) >= 9):
                errors[env] = "Телефон в формате +375291234567."
        elif len(value) < fl.min_len:
            errors[env] = f"«{fl.label}» слишком короткий — скопируйте его целиком."
    return errors


def save(
    service: Service,
    fields: Dict[str, str],
    model: Optional[str],
    status: str,
    message: str,
    source: str,
    facts: Optional[Dict[str, Any]] = None,
) -> None:
    f = _fernet()
    raw = _load_raw()
    for env, value in fields.items():
        raw["items"][env] = f.encrypt(value.strip().encode()).decode()
    if model and service.model_env:
        raw["meta"].setdefault("_models", {})[service.model_env] = model.strip()
    raw["meta"][service.id] = {
        "status": status,
        "message": message,
        "checked_at": int(time.time()),
        **({"facts": facts} if facts else {}),
    }
    _save_raw(raw)
    audit.info(
        "secret.saved service=%s fields=%s status=%s source=%s",
        service.id,
        ",".join(sorted(fields)),
        status,
        source,
    )


def delete(service: Service, source: str) -> None:
    raw = _load_raw()
    for fl in service.fields:
        # Аккаунты X удаляются по одному (x_remove_account), не вместе с ключом API.
        if fl.env != X_ENV:
            raw["items"].pop(fl.env, None)
    raw["meta"].pop(service.id, None)
    _save_raw(raw)
    audit.info("secret.deleted service=%s source=%s", service.id, source)


# ── Проверка ключей у самих сервисов ──────────────────────────────────────────

Result = Tuple[str, str]  # (status: ok | warn | bad, message)
_NOT_SUPPORTED = "Сохранено. Проверка для этого сервиса пока не поддерживается."


def _http_result(code: int, ok_message: str) -> Result:
    if 200 <= code < 300:
        return "ok", ok_message
    if code in (401, 403):
        return "bad", f"Ключ не подходит ({code})."
    if code == 402:
        return "warn", "Ключ рабочий, но на счёте сервиса нет денег (402)."
    if code == 429:
        return "warn", "Ключ рабочий, но лимит запросов сейчас исчерпан (429)."
    return "warn", f"Сервис ответил {code} — ключ сохранён, проверим позже."


async def _check_http(client: Any, service_id: str, values: Dict[str, str]) -> Result:
    p = ai_providers.BY_ID.get(service_id)
    if p is not None:
        # Бесплатный запрос (список моделей или проверка токена) — лимит не тратит.
        key = values.get(p.key_env, "") if p.key_env else ""
        if p.kind == "anthropic":
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        else:
            headers = {"Authorization": f"Bearer {key}"} if key else {}
        url = p.check_url or p.url(lambda env: values.get(env, "")) + "/models"
        resp = await client.get(url, headers=headers)
        return _http_result(resp.status_code, "Ключ работает.")
    if service_id == "newsapi":
        resp = await client.get(
            "https://newsapi.org/v2/top-headlines/sources",
            headers={"X-Api-Key": values["NEWS_API_KEY"]},
        )
        return _http_result(resp.status_code, "Ключ работает.")
    if service_id == "finnhub":
        resp = await client.get(
            "https://finnhub.io/api/v1/quote",
            params={"symbol": "AAPL"},
            headers={"X-Finnhub-Token": values["FINNHUB_API_KEY"]},
        )
        return _http_result(resp.status_code, "Ключ работает.")
    if service_id == "telegram":
        token = values["TELEGRAM_BOT_TOKEN"]
        resp = await client.get(f"https://api.telegram.org/bot{token}/getMe")
        if resp.status_code == 200:
            name = (resp.json().get("result") or {}).get("username", "")
            return "ok", f"Бот @{name} отвечает." if name else "Бот отвечает."
        return _http_result(resp.status_code, "")
    return "warn", _NOT_SUPPORTED


def telegram_chats(payload: Dict[str, Any], code: str = "") -> List[Dict[str, str]]:
    """Личные чаты из ответа getUpdates: те, кто писал боту (без групп и каналов).

    С кодом — только чат, приславший ровно этот код: его видно лишь в приложении,
    так что посторонний, написавший боту, в владельцы не попадёт.
    """
    seen: Dict[str, str] = {}
    for update in payload.get("result") or []:
        msg = update.get("message") or update.get("edited_message") or {}
        chat = msg.get("chat") or {}
        if chat.get("type") != "private" or "id" not in chat:
            continue
        if code and str(msg.get("text") or "").strip() != code:
            continue
        name = " ".join(
            x for x in (chat.get("first_name"), chat.get("last_name")) if x
        ) or str(chat.get("username") or "")
        seen[str(chat["id"])] = name
    return [{"id": k, "name": v} for k, v in seen.items()]


def bybit_permissions_result(info: Dict[str, Any]) -> Result:
    """Разбор ответа Bybit /v5/user/query-api."""
    perms = info.get("permissions") or {}
    if "Withdraw" in (perms.get("Wallet") or []):
        return (
            "bad",
            "У ключа включён вывод средств. Создайте ключ без права вывода — "
            "боту оно не нужно, а при утечке позволит украсть деньги.",
        )
    if str(info.get("readOnly")) == "1":
        return (
            "warn",
            "Ключ только для чтения: бот сможет смотреть баланс, но не торговать.",
        )
    ips = info.get("ips") or []
    note = "" if ips and ips != ["*"] else " Совет: привяжите ключ к IP сервера."
    return "ok", "Ключ работает: чтение ✓ торговля ✓ вывод средств выключен ✓." + note


def bybit_facts(info: Dict[str, Any]) -> Dict[str, Any]:
    """Что о ключе показать в кабинете: вывод, торговля, привязка к IP, срок."""
    perms = info.get("permissions") or {}
    ips = info.get("ips") or []
    until = str(info.get("expiredAt") or "")[:10]
    return {
        "withdraw": "Withdraw" in (perms.get("Wallet") or []),
        "trade": str(info.get("readOnly")) != "1",
        "ip_bound": bool(ips) and ips != ["*"],
        # Без срока Bybit пишет 1970 год.
        "until": until if until > "2000" else None,
    }


async def _check_bybit(
    values: Dict[str, str], testnet: bool, facts: Optional[Dict[str, Any]] = None
) -> Result:
    import ccxt.async_support as ccxt  # noqa: PLC0415

    ex = ccxt.bybit(
        {"apiKey": values["BYBIT_API_KEY"], "secret": values["BYBIT_API_SECRET"]}
    )
    if testnet:
        ex.set_sandbox_mode(True)
    try:
        resp = await ex.privateGetV5UserQueryApi()
        info = resp.get("result") or {}
        if facts is not None:
            facts.update(bybit_facts(info))
        return bybit_permissions_result(info)
    except ccxt.AuthenticationError:
        return "bad", "Bybit не принял ключ: проверьте API Key и Secret."
    except ccxt.NetworkError:
        return "warn", "Bybit не ответил — ключ сохранён, проверим позже."
    finally:
        await ex.close()


async def validate(
    service: Service,
    values: Dict[str, str],
    client: Any = None,
    testnet: bool = False,
    facts: Optional[Dict[str, Any]] = None,
) -> Result:
    """Проверка у сервиса. values — полный набор полей (новые + уже сохранённые).

    В `facts` складываются подробности о ключе, если сервис их отдаёт (Bybit).
    """
    missing = [
        f.label for f in service.fields if not f.optional and f.env not in values
    ]
    if missing:
        return (
            "warn",
            f"Сохранено. Чтобы сервис заработал, добавьте: {', '.join(missing)}.",
        )
    if service.validator is None:
        return "warn", _NOT_SUPPORTED
    if service.validator == "telethon":
        # Проверить ключи может только вход: код Telegram пришлёт по кнопке «Войти».
        if values.get(TG_SESSION_ENV):
            return "ok", "Ключи сохранены, вход в Telegram выполнен."
        return "warn", "Ключи сохранены. Нажмите «Войти» — Telegram пришлёт код."
    if service.validator == "bybit":
        return await _check_bybit(values, testnet, facts)
    import httpx  # noqa: PLC0415

    own = client is None
    client = client or httpx.AsyncClient(timeout=8)
    try:
        return await _check_http(client, service.validator, values)
    except httpx.HTTPError:
        return "warn", "Сервис не ответил — ключ сохранён, проверим позже."
    finally:
        if own:
            await client.aclose()
