"""Реестр настроек и /api/config (backend/bitbot/config/registry.py)."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from bitbot.api import data
from bitbot.config import keys
from bitbot.config import registry as reg
from bitbot.config.settings import Config
from tests.infra.test_bot_bus import FakeRedis


def test_every_setting_has_label_and_known_type():
    for s in reg.SETTINGS:
        assert s.label and s.group
        assert s.type in ("int", "float", "pct", "bool", "choice", "str"), s.key
        if s.type == "choice":
            assert s.options, s.key


def test_coerce_checks_type_and_range():
    s = reg.BY_KEY["MAX_POSITIONS"]
    assert reg.coerce(s, "5") == 5
    with pytest.raises(ValueError, match="Не больше 20"):
        reg.coerce(s, 21)
    with pytest.raises(ValueError, match="целое"):
        reg.coerce(s, 2.5)
    with pytest.raises(ValueError):
        reg.coerce(reg.BY_KEY["AUTO_EXECUTE"], "maybe")
    with pytest.raises(ValueError, match="Нет такого"):
        reg.coerce(reg.BY_KEY["MODE"], "yolo")
    with pytest.raises(ValueError, match="Не меньше 10"):
        reg.coerce(reg.BY_KEY["TELEGRAM_CONFIRM_TIMEOUT"], 5)
    # Дольше 2 минут на решение — сигнал устаревает.
    with pytest.raises(ValueError, match="Не больше 120"):
        reg.coerce(reg.BY_KEY["TELEGRAM_CONFIRM_TIMEOUT"], 300)


def _current():
    return {
        k: {"value": getattr(Config, s.config_attr, s.default)}
        for k, s in reg.BY_KEY.items()
    }


def test_validate_patch_rejects_unknown_and_readonly():
    _, errors = reg.validate_patch(Config, {"NOPE": 1, "REDIS_URL": "x"}, _current())
    assert set(errors) == {"NOPE", "REDIS_URL"}


def test_validate_patch_runs_config_validate(monkeypatch):
    monkeypatch.setattr(Config, "PAPER_TRADING", True)
    # Дневной лимит больше предельной просадки — Config.validate() это запрещает.
    patch_ = {"DAILY_LOSS_LIMIT": 0.3, "MAX_DRAWDOWN_PERCENT": 0.1}
    _, errors = reg.validate_patch(Config, patch_, _current())
    assert "_config" in errors and "DAILY_LOSS_LIMIT" in errors["_config"]


def test_validate_patch_leverage_min_max():
    _, errors = reg.validate_patch(
        Config, {"LEVERAGE_MIN": 10, "LEVERAGE_MAX": 5}, _current()
    )
    assert "LEVERAGE_MIN" in errors


def test_apply_patch_hot_and_restart():
    r, rc = FakeRedis(), MagicMock()
    rc.set_max_positions.return_value = True
    result = reg.apply_patch(rc, r, {"MAX_POSITIONS": 4, "VOLUME_SPIKE_THRESHOLD": 4.0})
    rc.set_max_positions.assert_called_once_with(4)
    assert result["applied_hot"] == ["MAX_POSITIONS"]
    assert result["pending_restart"] == ["VOLUME_SPIKE_THRESHOLD"]
    assert json.loads(r.hgetall(keys.CONFIG_OVERRIDES)["VOLUME_SPIKE_THRESHOLD"]) == 4.0


def test_hot_settings_apply_at_once_and_survive_old_overrides():
    from bitbot.config.runtime import RuntimeConfig

    r = FakeRedis()
    rc = RuntimeConfig(MagicMock(redis_client=r))
    assert rc.hot("TELEGRAM_WINDOW_MIN") == Config.TELEGRAM_WINDOW_MIN
    # значение из UI, сохранённое, когда настройка ещё требовала рестарта
    r.hset(keys.CONFIG_OVERRIDES, "TELEGRAM_SENTIMENT_CHANNELS", json.dumps("old"))
    assert rc.hot("TELEGRAM_SENTIMENT_CHANNELS") == "old"
    out = reg.apply_patch(rc, r, {"TELEGRAM_WINDOW_MIN": 15})
    assert out["applied_hot"] == ["TELEGRAM_WINDOW_MIN"]
    assert rc.hot("TELEGRAM_WINDOW_MIN") == 15
    assert reg.current_values(Config, rc, r)["TELEGRAM_WINDOW_MIN"]["value"] == 15
    rc.reset_to_defaults([])  # «Сброс настроек» стирает и их
    assert rc.hot("TELEGRAM_WINDOW_MIN") == Config.TELEGRAM_WINDOW_MIN


def test_apply_patch_none_removes_override():
    r = FakeRedis()
    r.hset(keys.CONFIG_OVERRIDES, "VOLUME_SPIKE_THRESHOLD", "4.0")
    reg.apply_patch(MagicMock(), r, {"VOLUME_SPIKE_THRESHOLD": None})
    assert "VOLUME_SPIKE_THRESHOLD" not in r.hgetall(keys.CONFIG_OVERRIDES)


def test_load_overrides_skips_invalid_values():
    r = FakeRedis()
    r.hset(keys.CONFIG_OVERRIDES, "VOLUME_SPIKE_THRESHOLD", "999")  # больше max
    r.hset(keys.CONFIG_OVERRIDES, "LOG_LEVEL", '"DEBUG"')
    assert reg.load_overrides(r) == {"LOG_LEVEL": "DEBUG"}


class _Cfg:
    VOLUME_SPIKE_THRESHOLD = 3.0
    SENTIMENT_BUY_THRESHOLD = 0.05

    def validate(self):
        if self.SENTIMENT_BUY_THRESHOLD > 0.2:
            raise ValueError("SENTIMENT_BUY_THRESHOLD too big")


def test_apply_overrides_sets_config_and_env(monkeypatch):
    monkeypatch.delenv("VOLUME_SPIKE_THRESHOLD", raising=False)
    r = FakeRedis()
    r.hset(keys.CONFIG_OVERRIDES, "VOLUME_SPIKE_THRESHOLD", "4.5")
    cfg = type("Cfg", (_Cfg,), {})
    assert reg.apply_overrides(cfg, r) == ["VOLUME_SPIKE_THRESHOLD"]
    assert cfg.VOLUME_SPIKE_THRESHOLD == 4.5
    assert os.environ["VOLUME_SPIKE_THRESHOLD"] == "4.5"
    monkeypatch.delenv("VOLUME_SPIKE_THRESHOLD", raising=False)


def test_apply_overrides_rolls_back_when_they_break_validate(monkeypatch):
    monkeypatch.delenv("SENTIMENT_BUY_THRESHOLD", raising=False)
    r = FakeRedis()
    r.hset(keys.CONFIG_OVERRIDES, "SENTIMENT_BUY_THRESHOLD", "0.25")
    cfg = type("Cfg", (_Cfg,), {})
    assert reg.apply_overrides(cfg, r) == []
    assert cfg.SENTIMENT_BUY_THRESHOLD == 0.05
    assert "SENTIMENT_BUY_THRESHOLD" not in os.environ


# ── /api/config ───────────────────────────────────────────────────────────────


@pytest.fixture()
def keyed(monkeypatch):
    monkeypatch.setenv("DASHBOARD_API_KEY", "secret")
    monkeypatch.setattr(Config, "PAPER_TRADING", True)
    from bitbot.api import app

    return TestClient(app, raise_server_exceptions=False)


H = {"X-API-Key": "secret"}


def test_schema_lists_public_fields(keyed):
    resp = keyed.get("/api/config/schema", headers=H)
    assert resp.status_code == 200
    first = resp.json()[0]
    assert {"key", "label", "type", "hot", "options"} <= first.keys()
    assert "hot_set" not in first


def test_patch_config_saves_and_reports(keyed):
    r = FakeRedis()
    with patch.object(data, "get_redis", return_value=r):
        resp = keyed.patch(
            "/api/config", json={"VOLUME_SPIKE_THRESHOLD": 4.0}, headers=H
        )
    assert resp.status_code == 200, resp.text
    assert resp.json()["pending_restart"] == ["VOLUME_SPIKE_THRESHOLD"]
    assert "config.changed" in [m["type"] for _, m in r.published]


def test_patch_config_rejects_invalid(keyed):
    with patch.object(data, "get_redis", return_value=FakeRedis()):
        resp = keyed.patch("/api/config", json={"MAX_POSITIONS": 99}, headers=H)
    assert resp.status_code == 422
    assert "MAX_POSITIONS" in resp.json()["error"]["fields"]


def test_changes_are_logged_with_old_and_new_value(keyed):
    r = FakeRedis()
    with patch.object(data, "get_redis", return_value=r):
        keyed.patch("/api/config", json={"VOLUME_SPIKE_THRESHOLD": 4.0}, headers=H)
        keyed.patch(
            "/api/config", json={"VOLUME_SPIKE_THRESHOLD": 4.0}, headers=H
        )  # то же
        hist = keyed.get("/api/config/history", headers=H).json()
    assert len(hist) == 1  # повтор того же значения в журнал не попадает
    (change,) = hist[0]["changes"]
    assert change["key"] == "VOLUME_SPIKE_THRESHOLD" and change["new"] == 4.0
    assert change["old"] != 4.0 and hist[0]["by"] == "app"
    assert change["label"]


def test_local_fallback_is_a_hot_toggle_and_off_by_default():
    s = reg.BY_KEY["LOCAL_FALLBACK"]
    assert s.type == "bool" and s.default is False and s.hot
    assert Config.LOCAL_FALLBACK is False


def test_settings_with_their_own_section_exist_in_the_registry():
    """Ключи из frontend/src/lib/where.ts (скрыты в «Параметрах», там ссылка на раздел)
    должны быть настоящими настройками: иначе ссылка ведёт в никуда."""
    import re
    from pathlib import Path

    text = Path("frontend/src/lib/where.ts").read_text(encoding="utf-8")
    keys = set(re.findall(r"^\s{2}([A-Z][A-Z_]+):", text, flags=re.M))
    assert len(keys) >= 15
    assert keys <= set(reg.BY_KEY), keys - set(reg.BY_KEY)


def test_network_modes_need_a_trained_model(monkeypatch, tmp_path):
    monkeypatch.setattr(Config, "SAC_MODEL_PATH", str(tmp_path / "sac_model.zip"))
    (tmp_path / "sac_model.zip").write_text("от прежнего движка")
    _, errors = reg.validate_patch(Config, {"MODE": "dqn"}, _current())
    assert "не обучена" in errors["MODE"]
    _, errors = reg.validate_patch(Config, {"MODE": "hybrid"}, _current())
    assert errors == {}  # пока модели нет, в Hybrid решает AI
    # уже выбранный режим не мешает менять остальное
    current = _current()
    current["MODE"] = {"value": "dqn"}
    _, errors = reg.validate_patch(Config, {"QUIET_HOURS": "15-0"}, current)
    assert errors == {}
    (tmp_path / "sac_model_futures.meta.json").write_text("{}")
    _, errors = reg.validate_patch(Config, {"MODE": "dqn"}, _current())
    assert errors == {}


def test_every_hot_setting_saves_and_reads_back():
    """Каждая «мгновенная» настройка сохраняется и читается своим методом RuntimeConfig.

    Ловит ссылку на несуществующий метод: так LEVERAGE_DD_THRESHOLD падал с 500 при сохранении.
    """
    from bitbot.config.runtime import RuntimeConfig

    r = FakeRedis()
    rc = RuntimeConfig(MagicMock(redis_client=r))
    for s in reg.SETTINGS:
        if s.hot_get is not None:
            s.hot_get(rc)
        if s.key in ("MODE", "MARKET_TYPE"):
            continue  # меняют режим работы бота целиком — проверяются своими тестами
        if s.hot_set is not None and s.default is not None:
            reg.apply_patch(rc, r, {s.key: s.default})
            assert reg.current_values(Config, rc, r)[s.key]["value"] == s.default, s.key


def _other_value(s, now):
    """Допустимое значение, отличное от нынешнего."""
    if s.type == "bool":
        return not now
    if s.type == "choice":
        return next(v for v, _ in s.options if v != now)
    if s.type == "str":
        texts = {"TRADING_HOURS": "8-20", "QUIET_HOURS": "22-6"}
        return texts.get(s.key, "https://example.com")
    lo = s.min if s.min is not None else 0
    hi = s.max if s.max is not None else now * 2
    v = (now + hi) / 2 if now < hi else (lo + now) / 2
    return int(v) if s.type == "int" else round(v, 6)


def test_reset_returns_every_setting_but_the_kept_ones(keyed):
    """«Сбросить всё» — это всё. Раньше 56 настроек (пороги защиты, стоп, плечо,
    уверенность) сброс не трогал."""
    from bitbot.config.runtime import RuntimeConfig

    r = FakeRedis()
    rc = RuntimeConfig(MagicMock(redis_client=r))
    rc.apply_market_profile("bluechip")

    def values():
        return {k: v["value"] for k, v in reg.current_values(Config, rc, r).items()}

    base = values()
    mine = {s.key: _other_value(s, base[s.key]) for s in reg.SETTINGS if not s.readonly}
    assert reg.apply_patch(rc, r, mine)["failed"] == []
    rc.set_alert_enabled("drawdown", False)
    stored = values()
    assert [k for k, v in mine.items() if stored[k] != v] == []

    with patch.object(data, "get_redis", return_value=r):
        out = keyed.post("/api/config/reset", headers=H).json()
    after = values()
    left = {k for k in base if after[k] != base[k]}
    assert left == set(RuntimeConfig.KEPT_ON_RESET)
    assert rc.get_alert_enabled("drawdown")
    assert rc.get_market_profile() == "bluechip"
    assert "COMMISSION_RATE" in out["pending_restart"]
    assert {"MAX_POSITIONS", "DAILY_LOSS_LIMIT"} <= set(out["applied_hot"])
    assert len(reg.load_history(r)[0]["changes"]) == len(mine) - len(left)


def test_shown_default_is_what_the_bot_really_uses():
    """«По умолчанию» в приложении — то же, что получит бот после сброса."""
    from bitbot.config.flags import BY_KEY as FLAGS
    from bitbot.config.flags import SWITCHES
    from bitbot.config.runtime import RuntimeConfig

    rc = RuntimeConfig(MagicMock(redis_client=FakeRedis()))
    rc.ensure_default_market_profile()  # стоп и пауза между циклами — из профиля
    for s in reg.SETTINGS:
        if s.key in os.environ or s.readonly:
            continue
        if (
            s.key in SWITCHES
        ):  # умолчание зависит от режима запуска; бот запускается в Paper
            assert FLAGS[s.key].paper == s.default, s.key
            continue
        assert reg.current_values(Config, rc, None)[s.key]["value"] == s.default, s.key
