"""Запуск сам по себе торговлю не начинает: ждёт «Запустить», кроме сбоя по настройке."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from bitbot.adapters.telegram.notifier import TelegramNotifier
from bitbot.config import keys
from bitbot.config.runtime import RuntimeConfig
from bitbot.config.runtime.trading import CRASH_WINDOW_S, CRASHES_PER_HOUR
from tests.infra.test_bot_bus import FakeRedis


@pytest.fixture()
def r():
    return FakeRedis()


@pytest.fixture()
def rc(r):
    return RuntimeConfig(MagicMock(redis_client=r))


def running(rc, r, ago=10):
    """Бот торговал, а `ago` секунд назад его отметки прервались."""
    rc.resume_by_owner()
    r.set(keys.RUN_PULSE, str(int(time.time()) - ago))


@pytest.mark.parametrize("last", [None, "signal"])
def test_launch_waits_for_the_button(rc, r, last):
    rc.set_hot("AUTO_RESUME", True)  # настройка про сбои, а не про включение
    rc.resume_by_owner()
    if last:
        rc.mark_stopped(last)
    assert rc.hold_on_start() == "launch"
    assert rc.is_paused() and r.get(keys.HOLD) == "launch"
    rc.resume_by_owner()
    assert not rc.is_paused() and not r.get(keys.HOLD)


def test_computer_was_off_for_long_is_a_launch_not_a_crash(rc, r):
    rc.set_hot("AUTO_RESUME", True)
    running(rc, r, ago=CRASH_WINDOW_S + 60)
    assert rc.hold_on_start() == "launch" and rc.is_paused()


def test_crash_waits_by_default_and_continues_when_allowed(rc, r):
    running(rc, r)
    assert rc.hold_on_start() == "crash" and rc.is_paused()
    rc.set_hot("AUTO_RESUME", True)
    running(rc, r)
    assert rc.hold_on_start() == "resumed" and not rc.is_paused()


def test_crash_loop_stops_trading_even_when_allowed(rc, r):
    rc.set_hot("AUTO_RESUME", True)
    running(rc, r)
    got = [rc.hold_on_start() for _ in range(CRASHES_PER_HOUR + 1)]
    assert got == ["resumed"] * CRASHES_PER_HOUR + ["crashes"]
    assert rc.is_paused()


def test_restart_from_the_app_keeps_everything_as_it_was(rc, r):
    rc.resume_by_owner()
    rc.mark_stopped("app")
    assert rc.hold_on_start() == "" and not rc.is_paused()
    # Бот был на паузе — и после сбоя с разрешением сам из неё не выйдет.
    rc.set_hot("AUTO_RESUME", True)
    running(rc, r)
    rc.set_paused(True)
    assert rc.hold_on_start() == "" and rc.is_paused()


def test_reset_to_defaults_does_not_start_trading(rc, r):
    rc.set_paused(True)
    rc.reset_to_defaults([])
    assert rc.is_paused()


async def test_master_switch_silences_everything_but_questions():
    n = TelegramNotifier("t", "42")
    n._send = AsyncMock(return_value=7)
    n.muted = lambda: True
    await n.notify("позиция без стопа")
    await n.notify("сделка", kind="position_open")
    await n.edit_notify("alarm", "просадка")
    n._send.assert_not_awaited()
    # Вопрос о сделке не глушим: без него ручное подтверждение пропускало бы всё.
    n._edit = AsyncMock(return_value=True)
    await n.ask_confirm({"symbol": "BTC/USDT", "action": "BUY"}, timeout=0)
    n._send.assert_awaited_once()
    n.muted = lambda: False
    await n.notify("сделка")
    assert n._send.await_count == 2


def test_every_ai_model_has_a_known_tier():
    from bitbot.config.ai_providers import PROVIDERS

    assert {m.tier for p in PROVIDERS for m in p.models} == {"fast", "mid", "smart"}


async def test_second_bot_in_the_process_reuses_the_health_server(monkeypatch):
    """Повтор после сбоя занимал порт второй раз и ронял весь процесс."""
    import asyncio

    from bitbot.workers import health_server as hs

    started = []

    class Server:
        def __init__(self, _config):
            started.append(self)

        async def serve(self):
            await asyncio.sleep(60)

    monkeypatch.setattr(hs.uvicorn, "Server", Server)
    monkeypatch.setattr(hs, "_server_task", None)
    monkeypatch.setattr(hs, "_bot", None)
    await hs.start_health_server("первый", port=1)
    await hs.start_health_server("второй", port=1)
    assert len(started) == 1 and hs._bot == "второй"
    hs._server_task.cancel()
