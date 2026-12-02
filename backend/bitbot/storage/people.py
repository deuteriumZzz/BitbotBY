"""Люди с доступом: приглашения, список и вход через Telegram.

Регистрации нет. Админ (TELEGRAM_CHAT_ID) заводит человека и получает ссылку на
бота: одноразовую, на сутки, в Redis лежит только её SHA-256. Кто её открыл, тот
называет боту свой постоянный Telegram ID — его сообщает сам Telegram. Ник совпал
с указанным в приглашении — доступ открыт; не совпал — решает админ.

Каждый человек — отдельный хеш Redis, меняются только нужные поля: бот отмечает
вход и одновременно админ закрывает доступ — одно не затирает другое.

Здесь нет ни сети, ни прав админа: сессии людей лежат под своим префиксом, поэтому
проверка входа админа (api/auth.check_session) их не видит и данных бота не отдаст.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

from bitbot.config import keys

INVITE_TTL = 24 * 3600  # ссылка-приглашение
ASK_TTL = 24 * 3600  # сколько ждём решения админа, если ник другой
SESSION_TTL = 12 * 3600
SIGNIN_TTL = 180  # вход из браузера: от нажатия до числа в Telegram
SIGNIN_PER_MINUTE = 120
MAX_PEOPLE = 100
NAME_LEN = 64

INVITED, WAITING, ACTIVE, BLOCKED = "invited", "waiting", "active", "blocked"

Person = Dict[str, str]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _str(v: Any) -> str:
    """Клиент Redis у бота отдаёт bytes, у панели — строки."""
    return v.decode() if isinstance(v, bytes) else str(v or "")


def clean(text: Any, limit: int = NAME_LEN) -> str:
    """Имя из Telegram — чужой текст: одна строка, без управляющих символов."""
    s = " ".join(str(text or "").split())
    return "".join(c for c in s if unicodedata.category(c)[0] != "C")[:limit]


def nick(text: Any) -> str:
    """«@Ivan», «t.me/ivan» → «ivan»; в Telegram регистр ника не важен."""
    s = clean(text).rsplit("/", 1)[-1].lstrip("@").lower()
    return s if all(c.isascii() and (c.isalnum() or c == "_") for c in s) else ""


# ── список ────────────────────────────────────────────────────────────────────


def _put(r: Any, pid: str, **fields: Any) -> None:
    for k, v in fields.items():
        r.hset(keys.PERSON_PREFIX + pid, k, str(v))


def get(r: Any, pid: str) -> Optional[Person]:
    raw = r.hgetall(keys.PERSON_PREFIX + pid) if pid else {}
    p = {_str(k): _str(v) for k, v in (raw or {}).items()}
    # Без id — обрывок: человека удалили, пока бот отмечал его вход.
    return p if p.get("id") == pid and p.get("status") else None


def everyone(r: Any) -> List[Person]:
    n = len(keys.PERSON_PREFIX)
    found = [get(r, _str(k)[n:]) for k in set(r.scan_iter(keys.PERSON_PREFIX + "*"))]
    return sorted((p for p in found if p), key=lambda p: float(p.get("created") or 0))


def _num(p: Person, field: str) -> float:
    try:
        return float(p.get(field) or 0)
    except ValueError:
        return 0.0


def allowed(p: Optional[Person]) -> bool:
    """Доступ открыт прямо сейчас: принят, не закрыт, срок не вышел."""
    if not p or p.get("status") != ACTIVE or not p.get("tg"):
        return False
    until = _num(p, "until")
    return until == 0 or time.time() < until


def by_telegram(r: Any, tg: str) -> Optional[Person]:
    """Человек с открытым доступом и таким Telegram ID."""
    # ponytail: перебор всех людей; индекс нужен, когда их станут тысячи.
    return next((p for p in everyone(r) if allowed(p) and p.get("tg") == str(tg)), None)


def state(p: Person) -> str:
    """Что показать админу: invited, waiting, active, blocked, burned, expired."""
    status, now = p.get("status", ""), time.time()
    if status == INVITED:
        return INVITED if _num(p, "invite_until") > now else "burned"
    if status == WAITING:
        return WAITING if _num(p, "asked") + ASK_TTL > now else "burned"
    if status == ACTIVE:
        return ACTIVE if allowed(p) else "expired"
    return BLOCKED


def public(p: Person) -> Dict[str, Any]:
    return {
        "id": p["id"],
        "name": p.get("name", ""),
        "username": p.get("username", ""),
        "state": state(p),
        "until": _num(p, "until") or None,
        "invite_until": _num(p, "invite_until") or None,
        "tg_bound": bool(p.get("tg")),
        "tg_name": p.get("tg_name", ""),
        "tg_username": p.get("tg_username", ""),
        "asked": _num(p, "asked") or None,
        "last_login": _num(p, "last_login") or None,
    }


# ── приглашение ───────────────────────────────────────────────────────────────


def _new_link(r: Any, pid: str, old: str = "") -> str:
    if old:
        r.delete(keys.INVITE_PREFIX + old)
    token = secrets.token_urlsafe(24)
    r.set(keys.INVITE_PREFIX + _sha(token), pid, ex=INVITE_TTL)
    _put(r, pid, invite=_sha(token), invite_until=int(time.time() + INVITE_TTL))
    return token


def invite(
    r: Any, name: str, username: str = "", until: float = 0
) -> Tuple[Person, str]:
    """Новый человек и токен его ссылки (показывается один раз)."""
    pid = secrets.token_hex(6)
    _put(
        r,
        pid,
        id=pid,
        name=clean(name),
        username=nick(username),
        until=int(until),
        created=time.time(),
        status=INVITED,
    )
    token = _new_link(r, pid)
    return get(r, pid) or {}, token


def relink(r: Any, p: Person) -> str:
    """Новая ссылка вместо прежней: старая больше не действует."""
    _put(r, p["id"], status=INVITED, tg="", tg_name="", tg_username="", asked=0)
    return _new_link(r, p["id"], p.get("invite", ""))


def claim(r: Any, token: str, user: Dict[str, Any]) -> Tuple[str, Optional[Person]]:
    """Открыли ссылку-приглашение: (ok | ask | already | no, человек).

    `user` — объект from из Telegram: id подделать нельзя, имя и ник — чужой текст.
    """
    tg = str(user.get("id") or "")
    key = keys.INVITE_PREFIX + _sha(token)
    p = get(r, _str(r.get(key)))
    if not tg or p is None or p["status"] != INVITED or p.get("invite") != _sha(token):
        return "no", None
    mine = by_telegram(r, tg)
    if mine:
        return "already", mine
    if not r.delete(key):  # из двух одновременных открытий сработает одно
        return "no", None
    got = nick(user.get("username"))
    same = bool(p.get("username")) and got == p["username"]
    now = int(time.time())
    _put(
        r,
        p["id"],
        tg=tg,
        tg_name=clean(f"{user.get('first_name') or ''} {user.get('last_name') or ''}"),
        tg_username=got,
        asked=now,
        invite="",
        status=ACTIVE if same else WAITING,
    )
    return ("ok" if same else "ask"), get(r, p["id"])


def decide(r: Any, pid: str, ok: bool) -> Optional[Person]:
    """Ответ админа «это он / не он». None — решать уже нечего."""
    p = get(r, pid)
    if p is None or state(p) != WAITING:
        return None
    if ok and by_telegram(r, p["tg"]):
        return None
    if ok:
        _put(r, pid, status=ACTIVE)
    else:
        _put(r, pid, status=INVITED, invite_until=0, tg="", asked=0)
    return get(r, pid)


def block(r: Any, pid: str) -> None:
    """Закрыть доступ: все входы человека перестают действовать сразу."""
    _put(r, pid, status=BLOCKED, cut=time.time())


def unblock(r: Any, p: Person) -> bool:
    if p["status"] != BLOCKED or not p.get("tg") or by_telegram(r, p["tg"]):
        return False
    _put(r, p["id"], status=ACTIVE)
    return True


def set_until(r: Any, pid: str, until: float) -> None:
    _put(r, pid, until=int(until))


def remove(r: Any, p: Person) -> None:
    if p.get("invite"):
        r.delete(keys.INVITE_PREFIX + p["invite"])
    r.delete(keys.PERSON_PREFIX + p["id"])


# ── сессия человека ───────────────────────────────────────────────────────────


def open_session(r: Any, p: Person, device: str = "") -> str:
    token = secrets.token_urlsafe(32)
    r.set(
        keys.MEMBER_SESSION_PREFIX + _sha(token),
        json.dumps(
            {"pid": p["id"], "tg": p["tg"], "iat": time.time(), "device": device}
        ),
        ex=SESSION_TTL,
    )
    _put(r, p["id"], last_login=int(time.time()))
    return token


def session_person(r: Any, token: str) -> Optional[Person]:
    """Чья это сессия; проверяет доступ каждый раз, поэтому закрытие мгновенное."""
    if r is None or not token:
        return None
    try:
        s = json.loads(_str(r.get(keys.MEMBER_SESSION_PREFIX + _sha(token))) or "null")
        p = get(r, str(s["pid"])) if isinstance(s, dict) else None
        if p is None or not allowed(p) or p["tg"] != s["tg"]:
            return None
        # Вошёл до закрытия доступа — снова открытый доступ старый вход не вернёт.
        return p if float(s["iat"]) > _num(p, "cut") else None
    except Exception:  # Redis недоступен или запись битая — не пускаем
        return None


def close_session(r: Any, token: str) -> None:
    if r is not None and token:
        r.delete(keys.MEMBER_SESSION_PREFIX + _sha(token))


# ── вход из браузера: число на экране и кнопки в Telegram ─────────────────────
#
# Браузер держит секрет и показывает число; в ссылке на бота — другой, открытый
# код. Чужую ссылку входа открыть мало: надо выбрать число, которое видно только
# на экране того, кто входит. Попытка одна.


def start_signin(r: Any) -> Optional[Dict[str, Any]]:
    """None — слишком много попыток входа за минуту."""
    rate = f"{keys.SIGNIN_RATE_PREFIX}{int(time.time() // 60)}"
    n = int(r.incr(rate))
    if n == 1:
        r.expire(rate, 120)
    # ponytail: общий предел на всех; по адресам — когда сервер станет публичным.
    if n > SIGNIN_PER_MINUTE:
        return None
    code, secret = secrets.token_urlsafe(16), secrets.token_urlsafe(32)
    rnd = secrets.SystemRandom()
    options = rnd.sample(range(10, 100), 3)
    number = rnd.choice(options)
    r.set(
        keys.SIGNIN_PREFIX + _sha(code),
        json.dumps({"s": _sha(secret), "n": number, "o": options}),
        ex=SIGNIN_TTL,
    )
    return {"code": code, "secret": secret, "number": number}


def _signin(r: Any, code: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    key = keys.SIGNIN_PREFIX + _sha(code)
    raw = _str(r.get(key)) if code else ""
    return key, json.loads(raw) if raw else None


def signin_options(r: Any, code: str, tg: str) -> Optional[List[int]]:
    """Числа для кнопок. Первый открывший ссылку закрепляет вход за собой."""
    key, req = _signin(r, code)
    if req is None:
        return None
    if not r.set(f"{key}:tg", str(tg), nx=True, ex=SIGNIN_TTL):
        if _str(r.get(f"{key}:tg")) != str(tg):
            return None
    return list(req["o"])


def answer_signin(r: Any, code: str, tg: str, number: str) -> Optional[bool]:
    """True — число верное; None — отвечать уже не на что."""
    key, req = _signin(r, code)
    if req is None or _str(r.get(f"{key}:tg")) != str(tg):
        return None
    ok = number == str(req["n"])
    if not r.set(f"{key}:a", "ok" if ok else "no", nx=True, ex=SIGNIN_TTL):
        return None
    return ok


def check_signin(r: Any, code: str, secret: str) -> Tuple[str, str]:
    """(pending | expired | denied | ok, Telegram ID вошедшего)."""
    key, req = _signin(r, code)
    if req is None or not hmac.compare_digest(_sha(secret), req["s"]):
        return "expired", ""
    answer = _str(r.get(f"{key}:a"))
    if not answer:
        return "pending", ""
    tg = _str(r.get(f"{key}:tg"))
    if not r.delete(key):  # сессию получит один запрос
        return "expired", ""
    return ("ok", tg) if answer == "ok" and tg else ("denied", "")
