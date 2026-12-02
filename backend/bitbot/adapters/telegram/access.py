"""Telegram-бот на двери: приглашения, вход по числу, ответ админа «это он».

Все решения о доступе — в storage/people.py; здесь только разговор. Незнакомому
человеку бот отвечает одной фразой и ничего о себе не рассказывает.
"""

from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, Optional

from bitbot.config import keys
from bitbot.infra.logger import mask_secrets
from bitbot.storage import people

logger = logging.getLogger(__name__)

INVITE = "i_"
SIGNIN = "l_"
CLOSED = "Доступ по приглашению."
STRANGER_PAUSE = 60  # незнакомцу отвечаем не чаще раза в минуту

Call = Callable[..., Awaitable[Any]]


def bot_link(bot: str, payload: str) -> str:
    return f"https://t.me/{bot}?start={payload}"


def welcome(name: str, markup: Optional[dict]) -> str:
    return f"Здравствуйте, {name}! Доступ открыт.\n" + (
        "Кабинет — по кнопке ниже."
        if markup
        else "Кабинет откроется отсюда кнопкой, когда у бота появится адрес в интернете."
    )


def _ask_text(p: people.Person) -> str:
    got = f"@{p['tg_username']}" if p.get("tg_username") else "без ника"
    want = f"@{p['username']}" if p.get("username") else "ник не указан"
    return (
        f"🚪 Ссылку для «{p['name']}» открыли:\n"
        f"{p.get('tg_name') or 'без имени'}, {got}\n"
        f"В приглашении: {want}\n\n"
        "Уточните у человека лично, его ли это аккаунт. Нет ответа за сутки — "
        "приглашение сгорит."
    )


class AccessDesk:
    """Сообщения и кнопки, связанные с входом. Остальное — не его дело."""

    def __init__(
        self,
        call: Call,
        admin_id: str,
        redis: Callable[[], Any],
        button: Callable[[], Optional[dict]],
        emit: Callable[[str, dict], None],
    ) -> None:
        self._call = call
        self._admin = admin_id
        self._redis = redis
        self._button = button
        self._emit = emit

    async def start(self) -> None:
        """Имя бота — для ссылок-приглашений и входа из браузера."""
        me = await self._call("getMe")
        r = self._redis()
        if r is not None and isinstance(me, dict) and me.get("username"):
            r.set(keys.TG_BOT_NAME, str(me["username"]))

    async def _say(self, to: Any, text: str, markup: Optional[dict] = None) -> None:
        await self._call(
            "sendMessage", chat_id=to, text=mask_secrets(text), reply_markup=markup
        )

    async def on_message(self, msg: Dict[str, Any]) -> bool:
        """True — сообщение разобрано здесь."""
        user, chat = msg.get("from") or {}, msg.get("chat") or {}
        tg = str(user.get("id") or "")
        admin = tg == self._admin
        if chat.get("type") != "private" or not tg or user.get("is_bot"):
            return False
        text = str(msg.get("text") or "").strip()
        payload = text[len("/start ") :].strip() if text.startswith("/start ") else ""
        r = self._redis()
        if r is None:
            return not admin
        if payload.startswith(SIGNIN):
            return await self._signin(r, tg, admin, payload[len(SIGNIN) :])
        if payload.startswith(INVITE):
            return await self._invite(r, tg, admin, payload[len(INVITE) :], user)
        if admin:
            return False
        p = people.by_telegram(r, tg)
        if p is None:
            await self._stranger(r, tg)
        else:
            await self._say(tg, welcome(p["name"], self._button()), self._button())
        return True

    async def _stranger(self, r: Any, tg: str) -> None:
        if r.set(f"{keys.STRANGER_PREFIX}{tg}", "1", nx=True, ex=STRANGER_PAUSE):
            await self._say(tg, CLOSED)

    async def _invite(
        self, r: Any, tg: str, admin: bool, token: str, user: Dict[str, Any]
    ) -> bool:
        if admin:
            await self._say(
                tg, "Это приглашение для другого человека, отправьте ссылку ему."
            )
            return True
        result, p = people.claim(r, token, user)
        if p is None:
            await self._stranger(r, tg)
            return True
        if result == "ask":
            logger.info("access: invite %s opened, waiting for the admin", p["id"])
            await self._say(tg, "Запрос отправлен. Доступ откроется после проверки.")
            await self._say(
                self._admin,
                _ask_text(p),
                {
                    "inline_keyboard": [
                        [
                            {"text": "Впустить", "callback_data": f"pa:{p['id']}"},
                            {"text": "Отказать", "callback_data": f"pd:{p['id']}"},
                        ]
                    ]
                },
            )
        else:
            await self._say(tg, welcome(p["name"], self._button()), self._button())
            if result == "ok":
                logger.info("access: %s joined by invite", p["id"])
                await self._say(
                    self._admin,
                    f"✅ {p['name']} (@{p['tg_username']}): приглашение принято, "
                    "доступ работает.",
                )
        if result != "already":
            self._emit("people.changed", {"id": p["id"], "state": result})
        return True

    async def _signin(self, r: Any, tg: str, admin: bool, code: str) -> bool:
        if not admin and people.by_telegram(r, tg) is None:
            await self._stranger(r, tg)
            return True
        options = people.signin_options(r, code, tg)
        if options is None:
            await self._say(tg, "Этот вход устарел. Нажмите «Войти» на сайте ещё раз.")
            return True
        await self._say(
            tg,
            "🔐 Вход в BitbotBY из браузера.\nНажмите число, которое видите на экране.\n\n"
            "Не открывали страницу входа сами? Значит, войти пытается кто-то другой: "
            "нажмите «Это не я», даже если число вам прислали.",
            {
                "inline_keyboard": [
                    [
                        {"text": str(n), "callback_data": f"l:{code}:{n}"}
                        for n in options
                    ],
                    [{"text": "Это не я", "callback_data": f"l:{code}:x"}],
                ]
            },
        )
        return True

    async def on_callback(self, q: Dict[str, Any]) -> None:
        tg = str((q.get("from") or {}).get("id") or "")
        msg = q.get("message") or {}
        kind, _, rest = str(q.get("data") or "").partition(":")
        r = self._redis()
        done = "Уже неактуально."
        if r is not None and kind == "l":
            code, _, number = rest.rpartition(":")
            ok = people.answer_signin(r, code, tg, number)
            if ok is not None:
                done = (
                    "✅ Вход подтверждён."
                    if ok
                    else "⛔ Вход отклонён. Если это были вы, начните вход заново."
                )
        elif r is not None and kind in ("pa", "pd"):
            if tg != self._admin:
                return  # кнопки админа нажимает только админ
            asked = people.get(r, rest)
            p = people.decide(r, rest, kind == "pa")
            if p is not None and asked is not None:
                logger.info("access: %s %s by the admin", rest, kind)
                if kind == "pa":
                    done = f"✅ Доступ для «{p['name']}» открыт."
                    await self._say(
                        p["tg"], welcome(p["name"], self._button()), self._button()
                    )
                else:
                    done = f"⛔ «{p['name']}»: отказано, приглашение погашено."
                    await self._say(asked["tg"], CLOSED)
                self._emit("people.changed", {"id": rest, "state": p["status"]})
        else:
            return
        await self._call("answerCallbackQuery", callback_query_id=q.get("id"))
        if msg.get("message_id"):
            await self._call(
                "editMessageText",
                chat_id=(msg.get("chat") or {}).get("id"),
                message_id=msg["message_id"],
                text=done,
            )
