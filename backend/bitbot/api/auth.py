"""
Вход в приложение без паролей.

Админ — владелец бота (TELEGRAM_CHAT_ID). Остальные входят только по приглашению
(storage/people.py) и получают другую сессию: `check_session` её не видит, поэтому
ни один маршрут с данными бота людям не отвечает.

- Telegram MiniApp: подпись initData (HMAC-SHA256 от токена бота, алгоритм
  Telegram), данные не старше суток.
- Браузер: число на экране, которое выбирают в Telegram (storage/people.py).
- Desktop: бот присылает владельцу в Telegram 6-значный код на 5 минут.

Обе ветки выдают сессию: случайный токен, в Redis хранится только его SHA-256.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from bitbot.config import keys, login_link
from bitbot.config import secrets as secrets_store
from bitbot.storage import people

SESSION_TTL = 12 * 3600
INIT_DATA_MAX_AGE = 24 * 3600
CODE_TTL = 300
CODE_MAX_ATTEMPTS = 5
CODE_RESEND_SEC = 30


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def owner_credentials() -> Tuple[Optional[str], Optional[str]]:
    """(токен бота, chat_id владельца) — из хранилища ключей или окружения."""
    return (
        secrets_store.get_value("TELEGRAM_BOT_TOKEN"),
        secrets_store.get_value("TELEGRAM_CHAT_ID"),
    )


def telegram_auth_configured() -> bool:
    token, owner = owner_credentials()
    return bool(token and owner)


def verify_init_data(
    init_data: str,
    bot_token: str,
    owner_id: str,
    now: Optional[float] = None,
    max_age: int = INIT_DATA_MAX_AGE,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Владелец бота: (пользователь, "") при успехе, иначе (None, код ошибки)."""
    user, code = read_init_data(init_data, bot_token, now, max_age)
    if user is not None and str(user["id"]) != str(owner_id):
        return None, "not_owner"
    return user, code


def read_init_data(
    init_data: str,
    bot_token: str,
    now: Optional[float] = None,
    max_age: int = INIT_DATA_MAX_AGE,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Кто открыл приложение в Telegram, с проверкой подписи. Прав не даёт."""
    if not init_data or not bot_token:
        return None, "bad_init_data"
    pairs = dict(urllib.parse.parse_qsl(init_data, keep_blank_values=True))
    received = pairs.pop("hash", "")
    if not received:
        return None, "bad_init_data"
    check_string = "\n".join(f"{k}={v}" for k, v in sorted(pairs.items()))
    secret = hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()
    expected = hmac.new(secret, check_string.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, received):
        return None, "bad_signature"
    try:
        auth_date = int(pairs.get("auth_date", "0"))
        user = json.loads(pairs.get("user", "{}"))
    except ValueError:
        return None, "bad_init_data"
    if auth_date <= 0 or (now or time.time()) - auth_date > max_age:
        return None, "expired"
    if not isinstance(user, dict) or not user.get("id"):
        return None, "bad_init_data"
    return user, ""


# ── Сессии ────────────────────────────────────────────────────────────────────


def _session_key(token: str) -> str:
    return keys.SESSION_PREFIX + _sha(token)


def create_session(r: Any, subject: str, source: str, device: str = "") -> str:
    token = secrets.token_urlsafe(32)
    r.set(
        _session_key(token),
        json.dumps(
            {"sub": subject, "src": source, "iat": int(time.time()), "device": device}
        ),
        ex=SESSION_TTL,
    )
    return token


def check_session(r: Any, token: str) -> Optional[Dict[str, Any]]:
    if r is None or not token:
        return None
    try:
        raw = r.get(_session_key(token))
    except Exception:
        return None
    if isinstance(raw, bytes):
        raw = raw.decode()
    if not isinstance(raw, str) or not raw:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return None


def drop_session(r: Any, token: str) -> None:
    if r is not None and token:
        r.delete(_session_key(token))


_SYSTEMS = (
    ("iPhone", "iPhone"),
    ("iPad", "iPad"),
    ("Android", "Android"),
    ("Mac OS", "Mac"),
    ("Windows", "Windows"),
    ("Linux", "Linux"),
)
_BROWSERS = (
    ("Edg/", "Edge"),
    ("YaBrowser", "Яндекс Браузер"),
    ("OPR/", "Opera"),
    ("Firefox", "Firefox"),
    ("Chrome", "Chrome"),
    ("Safari", "Safari"),
)


def device_name(user_agent: str, source: str) -> str:
    """«Mac, Chrome» — чтобы узнать устройство в списке; сам заголовок не храним."""
    system = next((n for mark, n in _SYSTEMS if mark in user_agent), "Устройство")
    if source in ("miniapp", "desktop"):
        return f"{system}, {'Telegram' if source == 'miniapp' else 'приложение'}"
    browser = next((n for mark, n in _BROWSERS if mark in user_agent), "браузер")
    return f"{system}, {browser}"


def _own_sessions(r: Any, token: str) -> Dict[str, Dict[str, Any]]:
    """Ключ Redis → вход того же человека, что и `token`. Нет входа — пусто."""
    person = None if check_session(r, token) else people.session_person(r, token)
    if person is None and not check_session(r, token):
        return {}
    prefix = keys.MEMBER_SESSION_PREFIX if person else keys.SESSION_PREFIX
    out = {}
    for key in set(r.scan_iter(prefix + "*")):
        try:
            s = json.loads(r.get(key) or "null")
        except ValueError:
            continue
        # У админа любой его вход — свой: ярлык, код, Telegram.
        if isinstance(s, dict) and (person is None or s.get("pid") == person["id"]):
            out[str(key)] = s
    return out


def list_sessions(r: Any, token: str) -> List[Dict[str, Any]]:
    """Где выполнен вход: свежие сверху. id — начало хеша, по нему не войти."""
    mine = _sha(token)
    rows = [
        {
            "id": key.rsplit(":", 1)[-1][:16],
            "device": s.get("device") or "Устройство",
            "at": int(s.get("iat") or 0),
            "current": key.endswith(mine),
        }
        for key, s in _own_sessions(r, token).items()
    ]
    return sorted(rows, key=lambda x: (not x["current"], -x["at"]))


def close_sessions(r: Any, token: str, session_id: str = "") -> int:
    """Закрыть один свой вход, а без session_id — все, включая этот."""
    found = [
        key
        for key in _own_sessions(r, token)
        if not session_id or key.rsplit(":", 1)[-1][:16] == session_id
    ]
    return int(r.delete(*found)) if found else 0


def bearer_token(headers: Any) -> str:
    value = headers.get("Authorization", "")
    return value[7:].strip() if value.startswith("Bearer ") else ""


# ── Код для Desktop ───────────────────────────────────────────────────────────


def issue_desktop_code(r: Any) -> Optional[str]:
    """Новый код или None, если прошлый запрошен меньше CODE_RESEND_SEC назад."""
    if not r.set(keys.DESKTOP_CODE_SENT, "1", nx=True, ex=CODE_RESEND_SEC):
        return None
    code = f"{secrets.randbelow(10**6):06d}"
    r.delete(keys.DESKTOP_CODE_TRIES)
    r.set(keys.DESKTOP_CODE, json.dumps({"h": _sha(code)}), ex=CODE_TTL)
    return code


def check_desktop_code(r: Any, code: str) -> str:
    """ok | expired | locked | wrong.

    Попытки считает INCR в Redis: параллельные запросы не обойдут лимит
    (прочитать-изменить-записать давало каждому из них один и тот же счётчик).
    """
    raw = r.get(keys.DESKTOP_CODE)
    if not raw:
        return "expired"
    state = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
    tries = int(r.incr(keys.DESKTOP_CODE_TRIES))
    if tries == 1:
        r.expire(keys.DESKTOP_CODE_TRIES, CODE_TTL)
    if tries > CODE_MAX_ATTEMPTS:
        return "locked"
    if hmac.compare_digest(_sha(str(code).strip()), state["h"]):
        # Одноразовый: из двух одновременных верных запросов вход получит один.
        return "ok" if r.delete(keys.DESKTOP_CODE) else "expired"
    return "locked" if tries >= CODE_MAX_ATTEMPTS else "wrong"


# ── Локальный вход лаунчера ───────────────────────────────────────────────────
#
# Только для запуска на своём компьютере: лаунчер включает BITBOT_LOCAL_MODE=1,
# кладёт в окружение случайный токен запуска и открывает приложение со ссылкой
# `#local=<токен>`. На сервере переменных нет, и этот вход выключен.
# Защита: токен ≥ 32 символов, сравнение за постоянное время, использовать можно
# один раз, 5 неверных попыток — блокировка на 10 минут, и запрос должен прийти
# на адрес localhost (защита от DNS-rebinding), а порт лаунчер открывает только
# на 127.0.0.1.

LOCAL_TOKEN_MIN = 32
LOCAL_MAX_FAILS = 5
LOCAL_LOCK_SEC = 600
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "[::1]"}


def local_login_token() -> str:
    """Токен запуска, если локальный вход включён; иначе пустая строка."""
    if os.getenv("BITBOT_LOCAL_MODE") != "1":
        return ""
    token = os.getenv("BITBOT_LOCAL_LOGIN_TOKEN", "")
    return token if len(token) >= LOCAL_TOKEN_MIN else ""


def _host_only(host_header: str) -> str:
    host = host_header.strip().lower()
    if host.startswith("["):  # [::1]:8080
        return host.split("]", 1)[0] + "]"
    return host.split(":", 1)[0]


def check_local_login(r: Any, token: str, host_header: str) -> str:
    """ok | disabled | host | locked | wrong | used."""
    expected = local_login_token()
    if not expected:
        return "disabled"
    if _host_only(host_header) not in _LOCAL_HOSTS:
        return "host"
    fails = r.get(keys.LOCAL_LOGIN_FAILS)
    if int(fails or 0) >= LOCAL_MAX_FAILS:
        return "locked"
    if login_link.consume(r, token):  # ссылка из Telegram (/app)
        return "ok"
    if not hmac.compare_digest(str(token).encode(), expected.encode()):
        if r.incr(keys.LOCAL_LOGIN_FAILS) == 1:
            r.expire(keys.LOCAL_LOGIN_FAILS, LOCAL_LOCK_SEC)
        return "wrong"
    # Один раз на токен запуска: повторное открытие той же ссылки не пускает.
    if not r.set(
        f"{keys.LOCAL_LOGIN_USED_PREFIX}{_sha(expected)[:16]}", "1", nx=True, ex=86400
    ):
        return "used"
    return "ok"


def _send_sync(chat_id: str, text: str, markup: Optional[dict] = None) -> bool:
    token, _ = owner_credentials()
    if not token or not chat_id:
        return False
    fields = {"chat_id": chat_id, "text": text}
    if markup:
        fields["reply_markup"] = json.dumps(markup)
    body = urllib.parse.urlencode(fields).encode()
    try:
        with urllib.request.urlopen(  # noqa: S310 — фиксированный хост Telegram
            f"https://api.telegram.org/bot{token}/sendMessage", data=body, timeout=10
        ) as resp:
            return resp.status == 200
    except Exception:
        return False


async def send_owner(text: str) -> bool:
    return await asyncio.to_thread(_send_sync, owner_credentials()[1] or "", text)


async def send_to(chat_id: str, text: str, markup: Optional[dict] = None) -> bool:
    return await asyncio.to_thread(_send_sync, chat_id, text, markup)


# ── Имя и фото из Telegram для кабинета ───────────────────────────────────────

PROFILE_TTL = 24 * 3600
PROFILE_RETRY = 600  # Telegram не ответил — спросим снова через 10 минут
PHOTO_MAX = 200 * 1024
_FILE_PATH = re.compile(r"^[\w./-]+$")


def _bot_get(token: str, method: str, **params: Any) -> Any:
    url = f"https://api.telegram.org/bot{token}/{method}?" + urllib.parse.urlencode(
        params
    )
    with urllib.request.urlopen(url, timeout=8) as resp:  # noqa: S310
        return json.loads(resp.read()).get("result")


def _photo(token: str, tg: str) -> Optional[str]:
    """Маленькое фото профиля как data:-ссылка. Адрес файла содержит токен бота,
    поэтому браузеру отдаём сами байты, а не ссылку."""
    found = _bot_get(token, "getUserProfilePhotos", user_id=tg, limit=1) or {}
    sizes = (found.get("photos") or [[]])[0]
    if not sizes:
        return None
    best = min(sizes, key=lambda s: abs(int(s.get("width") or 0) - 160))
    path = str((_bot_get(token, "getFile", file_id=best["file_id"]) or {})["file_path"])
    if not _FILE_PATH.match(path) or ".." in path:
        return None
    url = f"https://api.telegram.org/file/bot{token}/{path}"
    with urllib.request.urlopen(url, timeout=8) as resp:  # noqa: S310
        raw = resp.read(PHOTO_MAX + 1)
    if len(raw) > PHOTO_MAX or not raw.startswith(b"\xff\xd8"):  # только JPEG
        return None
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def telegram_profile(r: Any, tg: str) -> Dict[str, Optional[str]]:
    """Имя, ник и фото; ответ кэшируется на сутки. Ошибка Telegram — пустой профиль."""
    key = keys.TG_PROFILE_PREFIX + tg
    cached = r.get(key)
    if cached:
        return dict(json.loads(cached))
    token, _ = owner_credentials()
    out: Dict[str, Optional[str]] = {"name": None, "username": None, "photo": None}
    ttl = PROFILE_RETRY
    if token and tg.isdigit():  # у группы (отрицательный id) профиля человека нет
        try:
            chat = _bot_get(token, "getChat", chat_id=tg) or {}
            out["name"] = people.clean(chat.get("first_name")) or None
            out["username"] = people.nick(chat.get("username")) or None
            out["photo"] = _photo(token, tg)
            ttl = PROFILE_TTL
        except Exception:  # noqa: BLE001 — без фото кабинет тоже работает
            pass  # текст ошибки содержит адрес с токеном: в журнал его не пишем
    r.set(key, json.dumps(out), ex=ttl)
    return out
