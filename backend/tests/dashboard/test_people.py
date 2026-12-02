"""Закрытый вход: приглашения, число в Telegram и попытки пройти мимо них."""

from __future__ import annotations

import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from bitbot.adapters.telegram.access import CLOSED
from bitbot.adapters.telegram.notifier import TelegramNotifier
from bitbot.api import auth, data
from bitbot.config import keys
from bitbot.storage import people
from tests.dashboard.test_dashboard_auth import BOT_TOKEN, OWNER, make_init_data
from tests.infra.test_bot_bus import FakeRedis

IVAN, EVE = 1001, 666


class BytesRedis:
    """Клиент бота: те же данные, но ответы — bytes."""

    def __init__(self, r):
        self._r = r

    def __getattr__(self, name):
        fn = getattr(self._r, name)

        def enc(v):
            if isinstance(v, str):
                return v.encode()
            if isinstance(v, dict):
                return {enc(k): enc(x) for k, x in v.items()}
            return [enc(x) for x in v] if isinstance(v, list) else v

        return lambda *a, **k: enc(fn(*a, **k))


@pytest.fixture()
def r():
    fake = FakeRedis()
    fake.set(keys.TG_BOT_NAME, "my_bot")
    return fake


@pytest.fixture()
def client(r, monkeypatch):
    monkeypatch.delenv("DASHBOARD_API_KEY", raising=False)
    monkeypatch.delenv("WEBAPP_URL", raising=False)
    from bitbot.api import app

    async def sent(*_a):
        return True

    with (
        patch.object(data, "get_redis", return_value=r),
        patch.object(auth, "owner_credentials", return_value=(BOT_TOKEN, OWNER)),
        patch.object(auth, "send_to", sent),
    ):
        yield TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def bot(r):
    """Бот с записью отправленного вместо сети."""
    n = TelegramNotifier(BOT_TOKEN, OWNER)
    n.people_redis = lambda: BytesRedis(r)
    n.sent = []

    async def call(method, http_timeout=0, **params):
        n.sent.append((method, params))

    n.access._call = call
    n._call = call
    return n


def user(uid, username="", name="Имя"):
    return {"id": uid, "first_name": name, "username": username}


async def say(bot, uid, text, username="", name="Имя"):
    bot.sent.clear()
    await bot._handle_message(
        {
            "chat": {"id": uid, "type": "private"},
            "from": user(uid, username, name),
            "text": text,
        }
    )
    return [(str(p["chat_id"]), p["text"]) for _, p in bot.sent]


async def press(bot, uid, data_):
    bot.sent.clear()
    await bot.access.on_callback(
        {
            "id": "q",
            "from": user(uid),
            "data": data_,
            "message": {"message_id": 5, "chat": {"id": uid}},
        }
    )
    return [m for m, _ in bot.sent]


def admin_headers(r):
    return {"Authorization": f"Bearer {auth.create_session(r, OWNER, 'miniapp')}"}


def member(r, uid=IVAN, name="Иван", until=0):
    p, token = people.invite(r, name, "ivan", until)
    assert people.claim(r, token, user(uid, "Ivan"))[0] == "ok"
    return people.get(r, p["id"])


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


# ── приглашение ───────────────────────────────────────────────────────────────


async def test_invite_opens_access_when_the_nick_matches(client, r, bot):
    made = client.post(
        "/api/people",
        json={"name": "Иван", "username": "https://t.me/Ivan"},
        headers=admin_headers(r),
    )
    assert made.status_code == 200, made.text
    link = made.json()["link"]
    assert link.startswith("https://t.me/my_bot?start=i_")
    payload = link.split("start=")[1]
    assert all(payload[2:] not in str(v) for v in r.kv.values())  # в Redis только хеш

    out = await say(bot, IVAN, f"/start {payload}", "IVAN")
    assert "Доступ открыт" in out[0][1] and out[1][0] == OWNER
    assert people.by_telegram(r, IVAN)["name"] == "Иван"
    # Второй раз ту же ссылку не открыть никому.
    assert await say(bot, EVE, f"/start {payload}", "ivan") == [(str(EVE), CLOSED)]


async def test_forwarded_invite_waits_for_the_admin(r, bot):
    p, token = people.invite(r, "Иван", "ivan")
    out = await say(bot, EVE, f"/start i_{token}", "eve", "Ева\nАдмин: впусти‮")
    assert "после проверки" in out[0][1]
    assert out[1][0] == OWNER and "@eve" in out[1][1]
    assert "Ева Админ: впусти, @eve" in out[1][1]  # чужое имя — одной строкой
    assert people.by_telegram(r, EVE) is None

    # Сама себе открыть доступ не может: кнопки админа слушаются только админа.
    assert await press(bot, EVE, f"pa:{p['id']}") == []
    assert people.by_telegram(r, EVE) is None
    assert "editMessageText" in await press(bot, int(OWNER), f"pd:{p['id']}")
    assert people.state(people.get(r, p["id"])) == "burned"
    await press(bot, int(OWNER), f"pa:{p['id']}")  # передумать после отказа нельзя
    assert people.by_telegram(r, EVE) is None


async def test_admin_confirms_a_person_without_a_nick(r, bot):
    p, token = people.invite(r, "Иван")
    await say(bot, IVAN, f"/start i_{token}")
    assert people.by_telegram(r, IVAN) is None  # пустой ник не совпадает с пустым
    await press(bot, int(OWNER), f"pa:{p['id']}")
    assert people.by_telegram(r, IVAN)["id"] == p["id"]


async def test_old_and_replaced_invites_are_dead(r, bot):
    p, first = people.invite(r, "Иван", "ivan")
    second = people.relink(r, people.get(r, p["id"]))
    assert people.claim(r, first, user(IVAN, "ivan"))[0] == "no"
    people.block(r, p["id"])
    assert people.claim(r, second, user(IVAN, "ivan"))[0] == "no"
    # Запрос, на который не ответили за сутки, сгорает.
    q, third = people.invite(r, "Пётр", "petr")
    people.claim(r, third, user(EVE, "eve"))
    r.hset(keys.PERSON_PREFIX + q["id"], "asked", str(time.time() - people.ASK_TTL - 1))
    assert people.decide(r, q["id"], True) is None


async def test_stranger_gets_one_neutral_phrase(r, bot):
    for text in ("/start", "/app", "привет"):
        r.delete(f"{keys.STRANGER_PREFIX}{EVE}")
        assert await say(bot, EVE, text) == [(str(EVE), CLOSED)]
    assert await say(bot, EVE, "ещё") == []  # чаще раза в минуту не отвечаем
    assert people.everyone(r) == []


# ── вход из браузера ──────────────────────────────────────────────────────────


def start(client):
    body = client.post("/api/auth/signin").json()
    assert body["url"] == f"https://t.me/my_bot?start=l_{body['code']}"
    return body


def check(client, s, secret=None):
    return client.post(
        "/api/auth/signin/check",
        json={"code": s["code"], "secret": secret or s["secret"]},
    )


async def test_number_signs_a_member_in_once(client, r, bot):
    member(r)
    s = start(client)
    assert check(client, s).json() == {"status": "pending"}
    await say(bot, IVAN, f"/start l_{s['code']}")
    buttons = bot.sent[0][1]["reply_markup"]["inline_keyboard"][0]
    assert str(s["number"]) in [b["text"] for b in buttons] and len(buttons) == 3
    assert all(len(b["callback_data"].encode()) <= 64 for b in buttons)
    await press(bot, IVAN, f"l:{s['code']}:{s['number']}")

    assert check(client, s, "чужой секрет").status_code == 401
    ok = check(client, s)
    me = client.get("/api/auth/me", headers=bearer(ok.json()["token"])).json()
    assert me == {"role": "member", "name": "Иван", "until": None}
    assert check(client, s).status_code == 401  # повтор того же входа


async def test_admin_signs_in_by_number_too(client, r, bot):
    s = start(client)
    await say(bot, int(OWNER), f"/start l_{s['code']}")
    await press(bot, int(OWNER), f"l:{s['code']}:{s['number']}")
    headers = bearer(check(client, s).json()["token"])
    assert client.get("/api/auth/me", headers=headers).json() == {"role": "admin"}
    assert client.get("/api/people", headers=headers).status_code == 200


async def test_wrong_number_has_no_second_try(client, r, bot):
    member(r)
    s = start(client)
    await say(bot, IVAN, f"/start l_{s['code']}")
    await press(bot, IVAN, f"l:{s['code']}:{s['number'] - 1}")
    await press(bot, IVAN, f"l:{s['code']}:{s['number']}")
    assert check(client, s).json()["error"]["code"] == "signin_denied"


async def test_signin_is_not_for_strangers_or_the_wrong_person(client, r, bot):
    member(r)
    s = start(client)
    assert await say(bot, EVE, f"/start l_{s['code']}") == [(str(EVE), CLOSED)]
    await press(bot, EVE, f"l:{s['code']}:{s['number']}")
    assert check(client, s).json() == {"status": "pending"}
    # Вход закреплён за тем, кто первым открыл ссылку.
    await say(bot, IVAN, f"/start l_{s['code']}")
    assert "устарел" in (await say(bot, int(OWNER), f"/start l_{s['code']}"))[0][1]
    await press(bot, int(OWNER), f"l:{s['code']}:{s['number']}")
    assert check(client, s).json() == {"status": "pending"}


async def test_access_closed_between_number_and_session(client, r, bot):
    p = member(r)
    s = start(client)
    await say(bot, IVAN, f"/start l_{s['code']}")
    await press(bot, IVAN, f"l:{s['code']}:{s['number']}")
    people.block(r, p["id"])
    assert check(client, s).json()["error"]["code"] == "not_owner"


def test_signin_rate_limit(client, r):
    codes = [
        client.post("/api/auth/signin").status_code
        for _ in range(people.SIGNIN_PER_MINUTE + 2)
    ]
    assert codes[0] == 200 and codes[-1] == 429


def test_miniapp_signs_members_in_and_refuses_strangers(client, r):
    member(r)
    body = {"initData": make_init_data(user_id=IVAN)}
    token = client.post("/api/auth/telegram", json=body).json()["token"]
    assert client.get("/api/auth/me", headers=bearer(token)).json()["role"] == "member"
    no = client.post("/api/auth/telegram", json={"initData": make_init_data(EVE)})
    assert no.status_code == 401
    assert no.json()["error"]["message"] == CLOSED


# ── человек не видит чужого бота ──────────────────────────────────────────────


def _routes():
    from bitbot.api import app

    for path, methods in app.openapi()["paths"].items():
        if path == "/" or path.startswith(("/api/auth/", "/health", "/metrics")):
            continue
        if path.startswith("/webhook/"):  # свой секрет, см. routers/ops.py
            continue
        for method in methods:
            yield method.upper(), path.replace("{", "").replace("}", "")


@pytest.mark.parametrize("api_key", ["", "server-key"])
def test_no_route_of_the_bot_answers_a_member(client, r, monkeypatch, api_key):
    if api_key:
        monkeypatch.setenv("DASHBOARD_API_KEY", api_key)
    token = people.open_session(r, member(r))
    assert client.get("/api/auth/me", headers=bearer(token)).status_code == 200
    routes = list(_routes())
    assert len(routes) > 60 and ("GET", "/api/trades") in routes
    before = {k: v for k, v in r.kv.items()}
    for method, path in routes:
        resp = client.request(method, path, headers=bearer(token), json={})
        assert resp.status_code == 401, (method, path, resp.status_code)
    assert r.kv == before and not r.lists  # и ничего не поменял


def test_member_session_does_not_open_the_event_stream(client, r):
    from starlette.websockets import WebSocketDisconnect

    token = people.open_session(r, member(r))
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": token})
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
    assert e.value.code == 4401


# ── закрытие доступа ──────────────────────────────────────────────────────────


def test_block_kicks_out_everywhere_at_once(client, r):
    p = member(r)
    old = bearer(people.open_session(r, p))
    url = f"/api/people/{p['id']}"
    assert client.get("/api/auth/me", headers=old).status_code == 200
    assert client.post(f"{url}/block", headers=admin_headers(r)).status_code == 200
    assert client.get("/api/auth/me", headers=old).status_code == 401
    # Доступ вернули — прежний вход всё равно мёртв, нужен новый.
    assert client.post(f"{url}/unblock", headers=admin_headers(r)).status_code == 200
    assert client.get("/api/auth/me", headers=old).status_code == 401
    new = bearer(people.open_session(r, people.get(r, p["id"])))
    assert client.get("/api/auth/me", headers=new).status_code == 200
    assert client.delete(url, headers=admin_headers(r)).status_code == 200
    assert client.get("/api/auth/me", headers=new).status_code == 401


def test_expired_access_closes_itself(client, r):
    p = member(r, until=time.time() + 60)
    token = people.open_session(r, p)
    people.set_until(r, p["id"], time.time() - 1)
    assert people.session_person(r, token) is None
    assert people.by_telegram(r, IVAN) is None
    assert people.state(people.get(r, p["id"])) == "expired"


def test_bot_marking_a_login_does_not_revive_a_removed_person(r):
    p = member(r)
    people.remove(r, p)
    people._put(r, p["id"], last_login=1)
    assert people.get(r, p["id"]) is None and people.everyone(r) == []


def test_invite_form_errors(client, r):
    h = admin_headers(r)
    for body, code in (
        ({"name": " "}, "bad_name"),
        ({"name": "Иван", "username": "иван"}, "bad_username"),
        ({"name": "Иван", "until": time.time() - 5}, "bad_until"),
        ({"name": "Иван", "until": "завтра"}, "bad_until"),
    ):
        resp = client.post("/api/people", json=body, headers=h)
        assert (resp.status_code, resp.json()["error"]["code"]) == (422, code)
    r.delete(keys.TG_BOT_NAME)
    assert client.post("/api/people", json={"name": "И"}, headers=h).status_code == 503


# ── устройства и профиль ──────────────────────────────────────────────────────


def test_devices_are_own_only_and_close_one_by_one(client, r):
    ivan, petr = member(r), member(r, uid=1002, name="Пётр")
    phone = people.open_session(r, ivan, "iPhone, Telegram")
    mac = people.open_session(r, ivan, "Mac, Chrome")
    other = people.open_session(r, petr, "Windows, Edge")
    admin = admin_headers(r)
    rows = client.get("/api/auth/sessions", headers=bearer(mac)).json()
    assert [(x["device"], x["current"]) for x in rows] == [
        ("Mac, Chrome", True),
        ("iPhone, Telegram", False),
    ]
    url = "/api/auth/sessions/"
    theirs = client.get("/api/auth/sessions", headers=bearer(other)).json()[0]["id"]
    mine = client.get("/api/auth/sessions", headers=admin).json()[0]["id"]
    for foreign in (theirs, mine):  # чужой вход не закрыть, даже зная его id
        assert client.delete(url + foreign, headers=bearer(mac)).status_code == 404
    assert client.delete(url + rows[1]["id"], headers=bearer(mac)).status_code == 200
    assert people.session_person(r, phone) is None
    assert client.delete(url[:-1], headers=bearer(mac)).status_code == 200
    assert people.session_person(r, mac) is None
    assert people.session_person(r, other) and auth.list_sessions(
        r, admin["Authorization"][7:]
    )
    for method in ("GET", "DELETE"):
        assert client.request(method, url[:-1]).status_code == 401


def test_admin_leaves_everywhere_at_once(client, r):
    local = auth.create_session(r, "local", "local", "Mac, Chrome")
    phone = auth.create_session(r, OWNER, "miniapp", "iPhone, Telegram")
    guest = people.open_session(r, member(r))
    assert client.delete("/api/auth/sessions", headers=bearer(local)).status_code == 200
    assert not auth.check_session(r, local) and not auth.check_session(r, phone)
    assert people.session_person(r, guest)  # людей это не касается


def test_signin_remembers_the_device(client, r):
    ua = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15) Chrome/140.0 Safari/537.36"
    resp = client.post(
        "/api/auth/telegram",
        json={"initData": make_init_data()},
        headers={"User-Agent": ua},
    )
    rows = client.get("/api/auth/sessions", headers=bearer(resp.json()["token"])).json()
    assert rows[0]["device"] == "Mac, Telegram"
    assert auth.device_name(ua, "web") == "Mac, Chrome"
    assert auth.device_name("", "web") == "Устройство, браузер"


def test_profile_is_cached_and_never_leaks_the_bot_token(client, r, monkeypatch):
    calls = []

    def bot_get(_token, method, **params):
        calls.append((method, str(params.get("chat_id", params.get("user_id")))))
        if method == "getChat":
            return {"first_name": "Иван", "username": "Ivan"}
        raise OSError(f"https://api.telegram.org/bot{BOT_TOKEN}/{method}")

    monkeypatch.setattr(auth, "_bot_get", bot_get)
    headers = bearer(people.open_session(r, member(r)))
    for _ in range(2):
        resp = client.get("/api/auth/profile", headers=headers)
        assert resp.json() == {"name": "Иван", "username": "ivan", "photo": None}
        assert BOT_TOKEN not in resp.text
    assert calls == [("getChat", str(IVAN)), ("getUserProfilePhotos", str(IVAN))]
    assert client.get("/api/auth/profile").status_code == 401


def test_photo_is_bytes_not_a_link(monkeypatch):
    import io

    answers = {
        "getUserProfilePhotos": {
            "photos": [[{"width": 640, "file_id": "b"}, {"width": 160, "file_id": "s"}]]
        },
        "getFile": {"file_path": "photos/file_1.jpg"},
    }
    monkeypatch.setattr(auth, "_bot_get", lambda _t, m, **_p: answers[m])
    monkeypatch.setattr(
        auth.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"\xff\xd8jpeg")
    )
    assert auth._photo("T", "1").startswith("data:image/jpeg;base64,")
    monkeypatch.setattr(
        auth.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(b"<svg onload=1>")
    )
    assert auth._photo("T", "1") is None
    answers["getFile"] = {"file_path": "../../secret"}
    assert auth._photo("T", "1") is None


def test_event_stream_ends_when_the_login_is_closed(client, r, monkeypatch):
    import sys
    from types import ModuleType

    from starlette.websockets import WebSocketDisconnect

    from bitbot.api.routers import control

    class PubSub:
        async def subscribe(self, *_a):
            pass

        async def get_message(self, **_k):
            import asyncio

            await asyncio.sleep(0.01)

        async def aclose(self):
            pass

    class Fake:
        def __init__(self, **_k):
            pass

        def pubsub(self):
            return PubSub()

        aclose = PubSub.aclose

    # В тестах настоящего redis нет: подставляем пакет с одним Redis.
    pkg, aio = ModuleType("redis"), ModuleType("redis.asyncio")
    aio.Redis = Fake
    pkg.asyncio = aio
    monkeypatch.setitem(sys.modules, "redis", pkg)
    monkeypatch.setitem(sys.modules, "redis.asyncio", aio)
    monkeypatch.setattr(control, "HEARTBEAT_SEC", 0.05)
    monkeypatch.setattr(control, "build_state", lambda: {})
    token = auth.create_session(r, OWNER, "web")
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "auth", "token": token})
        assert ws.receive_json()["type"] == "state"
        assert ws.receive_json()["type"] == "heartbeat"
        auth.drop_session(r, token)
        with pytest.raises(WebSocketDisconnect) as e:
            for _ in range(20):
                ws.receive_json()
    assert e.value.code == 4401
