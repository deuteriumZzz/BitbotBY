"""Люди с доступом: список, приглашения, закрытие. Только для админа."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from bitbot.adapters.telegram.access import CLOSED, INVITE, bot_link, welcome
from bitbot.adapters.telegram.notifier import SCREEN_HOME, app_button
from bitbot.api import auth, data
from bitbot.api.routers.control import (
    _body,
    _control_denied,
    _err,
    _owner_only,
    _redis_str,
)
from bitbot.config import keys
from bitbot.storage import bot_bus, people

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/people", dependencies=[Depends(_owner_only)])

MAX_UNTIL = 10 * 365 * 86400

_NO_BOT = (
    "Сначала подключите Telegram-бота: приглашение — это ссылка на него. "
    "Если ключ уже сохранён, перезапустите бота."
)


def _open(request: Request) -> Tuple[Any, Optional[JSONResponse]]:
    denied = _control_denied(request)
    if denied is not None:
        return None, denied
    r = data.get_redis()
    if r is None:
        return None, _err(503, "bot_unreachable", "Нет связи: Redis недоступен.")
    return r, None


def _person(r: Any, pid: str) -> Tuple[people.Person, Optional[JSONResponse]]:
    p = people.get(r, pid)
    if p is None:
        return {}, _err(404, "unknown_person", "Такого человека нет в списке.")
    return p, None


def _until(value: Any) -> Optional[float]:
    """Срок доступа: 0 — без срока; None — число не годится."""
    if value in (None, 0):
        return 0.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    left = float(value) - time.time()
    return float(value) if 0 < left < MAX_UNTIL else None


def _changed(r: Any, pid: str, what: str) -> None:
    logger.info("access: %s %s by the admin", pid, what)
    bot_bus.emit(r, "people.changed", {"id": pid, "state": what})


def _reply(r: Any, pid: str, link: str = "") -> JSONResponse:
    p = people.get(r, pid)
    out: Dict[str, Any] = {"person": people.public(p) if p else None}
    if link:
        out["link"] = bot_link(_redis_str(r, keys.TG_BOT_NAME) or "", INVITE + link)
    return JSONResponse(out)


@router.get("")
async def list_people(request: Request) -> JSONResponse:
    r, denied = _open(request)
    if denied is not None:
        return denied
    return JSONResponse(
        {
            "bot": _redis_str(r, keys.TG_BOT_NAME),
            # Кабинет открывается из Telegram, только когда у бота есть https-адрес.
            "online": app_button(SCREEN_HOME) is not None,
            "people": [people.public(p) for p in people.everyone(r)],
        }
    )


@router.post("")
async def invite_person(request: Request) -> JSONResponse:
    r, denied = _open(request)
    if denied is not None:
        return denied
    body = await _body(request)
    name, raw_nick = people.clean(body.get("name")), people.clean(body.get("username"))
    until = _until(body.get("until"))
    if not name:
        return _err(422, "bad_name", "Напишите имя, чтобы узнавать человека в списке.")
    if raw_nick and not people.nick(raw_nick):
        return _err(422, "bad_username", "Ник в Telegram — латиница, цифры и «_».")
    if until is None:
        return _err(422, "bad_until", "Срок доступа должен быть в будущем.")
    if not _redis_str(r, keys.TG_BOT_NAME):
        return _err(503, "no_bot", _NO_BOT)
    if len(people.everyone(r)) >= people.MAX_PEOPLE:
        return _err(409, "too_many", "Список полон. Удалите тех, кому доступ не нужен.")
    p, token = people.invite(r, name, raw_nick, until)
    _changed(r, p["id"], "invited")
    return _reply(r, p["id"], token)


@router.patch("/{pid}")
async def change_person(pid: str, request: Request) -> JSONResponse:
    r, denied = _open(request)
    if denied is not None:
        return denied
    _, missing = _person(r, pid)
    if missing is not None:
        return missing
    until = _until((await _body(request)).get("until"))
    if until is None:
        return _err(422, "bad_until", "Срок доступа должен быть в будущем.")
    people.set_until(r, pid, until)
    _changed(r, pid, "until")
    return _reply(r, pid)


@router.delete("/{pid}")
async def delete_person(pid: str, request: Request) -> JSONResponse:
    r, denied = _open(request)
    if denied is not None:
        return denied
    p, missing = _person(r, pid)
    if missing is not None:
        return missing
    people.remove(r, p)
    _changed(r, pid, "removed")
    return JSONResponse({"ok": True})


@router.post("/{pid}/{action}")
async def act_on_person(pid: str, action: str, request: Request) -> JSONResponse:
    r, denied = _open(request)
    if denied is not None:
        return denied
    p, missing = _person(r, pid)
    if missing is not None:
        return missing
    link = ""
    if action in ("approve", "deny"):
        if people.decide(r, pid, action == "approve") is None:
            return _err(409, "stale", "Решать уже нечего: запрос закрыт или устарел.")
        if action == "approve":
            button = app_button(SCREEN_HOME)
            await auth.send_to(p["tg"], welcome(p["name"], button), button)
        else:
            await auth.send_to(p["tg"], CLOSED)
    elif action == "block":
        people.block(r, pid)
    elif action == "unblock":
        if not people.unblock(r, p):
            return _err(409, "no_telegram", "Выдайте новую ссылку: человек не входил.")
    elif action == "link":
        if not _redis_str(r, keys.TG_BOT_NAME):
            return _err(503, "no_bot", _NO_BOT)
        link = people.relink(r, p)
    else:
        return _err(404, "unknown_action", "Нет такого действия.")
    _changed(r, pid, action)
    return _reply(r, pid, link)
