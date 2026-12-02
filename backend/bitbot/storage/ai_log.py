"""Журнал AI: что спросили, что ответил, что из ответа отброшено и почему.

Отдельно от журнала решений: вопрос целиком — это десятки килобайт, а там из каждой строки
учится мета-модель. Файл на день, хранится `KEEP_DAYS` дней. Ключи маскируются. Запись
никогда не бросает исключений — журнал не должен ронять торговый цикл.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from glob import glob
from typing import Any, Dict, Iterator, List, Optional

from bitbot.infra.logger import TRACE_ID, mask_secrets

logger = logging.getLogger(__name__)

DIR = "data/ai_log"
KEEP_DAYS = 30
TEXT_LIMIT = 60_000
_ID = re.compile(r"^(\d{4}-\d{2}-\d{2})\.[0-9a-f]{8}$")
_HEAVY = ("prompt", "answer")  # в списке не нужны, приходят по одной записи


def _clean(value: Any) -> str:
    return mask_secrets(str(value or ""))[:TEXT_LIMIT]


def write(**fields: Any) -> None:
    try:
        now = datetime.now(timezone.utc)
        day = now.date().isoformat()
        rec = {
            "id": f"{day}.{secrets.token_hex(4)}",
            "ts": now.isoformat(),
            "trace_id": TRACE_ID.get(),
            **fields,
        }
        for key in (*_HEAVY, "error"):
            if key in rec:
                rec[key] = _clean(rec[key])
        os.makedirs(DIR, exist_ok=True)
        path = os.path.join(DIR, f"{day}.jsonl")
        fresh = not os.path.exists(path)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        if fresh:
            _forget_old(now)
    except Exception as exc:
        logger.warning("AI log write failed: %s", exc)


def _forget_old(now: datetime) -> None:
    last = (now - timedelta(days=KEEP_DAYS)).date().isoformat()
    for path in glob(os.path.join(DIR, "????-??-??.jsonl")):
        if os.path.basename(path)[:10] < last:
            os.remove(path)


def _day(path: str) -> Iterator[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        lines = f.readlines()
    for line in reversed(lines):
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            yield rec


def read(limit: int = 50, since: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """Последние запросы, свежие сверху, без текста вопроса и ответа."""
    out: List[Dict[str, Any]] = []
    for path in sorted(glob(os.path.join(DIR, "????-??-??.jsonl")), reverse=True):
        for rec in _day(path):
            if since and datetime.fromisoformat(str(rec["ts"])) < since:
                return out
            out.append({k: v for k, v in rec.items() if k not in _HEAVY})
            if len(out) >= limit:
                return out
    return out


def get(record_id: str) -> Optional[Dict[str, Any]]:
    m = _ID.match(record_id)
    path = os.path.join(DIR, f"{m.group(1)}.jsonl") if m else ""
    if not path or not os.path.exists(path):
        return None
    return next((r for r in _day(path) if r.get("id") == record_id), None)
