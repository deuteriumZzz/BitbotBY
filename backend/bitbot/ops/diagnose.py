"""«Что с ботом»: почему молчал, почему торгует хуже, где ошибается AI — словами и цифрами.

Чистый расчёт по тому, что бот уже записал: журнал решений, сделки, журнал AI, история
настроек. Ничего не меняет. Вывод «стал хуже» делается, только если разницу с прошлым
периодом нельзя объяснить случайностью: на малом числе сделок итог скачет сам по себе.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence

GAP_S = 45 * 60  # цикл самое редкое раз в 15 минут: три пропущенных подряд — молчал
MIN_TRADES = 20  # меньше — о качестве торговли судить рано
WORSE_T = 2.0
TIMELINE = 40

STOP_TEXT = {
    "signal": "остановлен командой (перезапуск или обновление)",
    "app": "перезапущен из приложения",
}


def _at(value: Any) -> datetime:
    t = datetime.fromisoformat(str(value))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _find(level: str, area: str, title: str, text: str) -> Dict[str, str]:
    return {"level": level, "area": area, "title": title, "text": text}


def _hours(seconds: float) -> str:
    h, m = divmod(int(seconds // 60), 60)
    return f"{h} ч {m} мин" if h else f"{m} мин"


def silence(
    records: Sequence[Dict[str, Any]], start: datetime, now: datetime
) -> List[Dict[str, Any]]:
    """Промежутки, когда бот ничего не писал, и почему — насколько это видно."""
    recs = sorted(((_at(r["ts"]), r) for r in records), key=lambda x: x[0])
    gaps = []
    pairs = list(zip(recs, recs[1:]))
    if recs:
        pairs.append((recs[-1], (now, {"kind": "now"})))
    for (a, before), (b, after) in pairs:
        if b <= start or (b - a).total_seconds() < GAP_S:
            continue
        if before.get("kind") == "lifecycle" and before.get("event") == "stop":
            why = STOP_TEXT.get(str(before.get("reason")), "остановлен")
        elif after.get("kind") == "run_config":
            why = "выключился без предупреждения: питание, сон компьютера или Docker"
        elif after.get("kind") == "now":
            why = "молчит до сих пор: выключен, на паузе или компьютер спит"
        else:
            why = "пауза или сон компьютера: бот не перезапускался"
        a = max(a, start)
        gaps.append({"from": a, "to": b, "s": (b - a).total_seconds(), "why": why})
    return gaps


def trade_stats(trades: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    pnl = [float(t["pnl"]) for t in trades]
    return {
        "n": len(pnl),
        "pnl": round(sum(pnl), 2),
        "avg": round(sum(pnl) / len(pnl), 2) if pnl else 0.0,
        "win_rate": round(sum(p > 0 for p in pnl) / len(pnl), 3) if pnl else None,
        "fees": round(sum(float(t.get("fees") or 0.0) for t in trades), 2),
    }


def split_by(
    trades: Iterable[Dict[str, Any]], key: str, first_word: bool = False
) -> List[Dict[str, Any]]:
    """Итог по группам, самые убыточные сверху."""
    groups: Dict[str, List[float]] = defaultdict(list)
    for t in trades:
        name = str(t.get(key) or "")
        groups[re.split(r"[\s=]", name)[0] if first_word else name].append(
            float(t["pnl"])
        )
    rows = [
        {"name": k, "n": len(v), "pnl": round(sum(v), 2)} for k, v in groups.items()
    ]
    return sorted(rows, key=lambda r: r["pnl"])


def welch_t(now: Sequence[float], before: Sequence[float]) -> float:
    """Насколько новое среднее отличается от прежнего, в стандартных ошибках."""
    if len(now) < 2 or len(before) < 2:
        return 0.0
    se = math.sqrt(
        statistics.variance(now) / len(now) + statistics.variance(before) / len(before)
    )
    return (statistics.fmean(now) - statistics.fmean(before)) / se if se else 0.0


def _trading(
    cur: List[Dict[str, Any]], prev: List[Dict[str, Any]], by_exit: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    s, p = trade_stats(cur), trade_stats(prev)
    if not cur:
        return [
            _find("info", "trade", "Сделок не было", "За период ни одной закрытой.")
        ]
    out = []
    t = welch_t([float(x["pnl"]) for x in cur], [float(x["pnl"]) for x in prev])
    if min(s["n"], p["n"]) < MIN_TRADES:
        out.append(
            _find(
                "info",
                "trade",
                "Сравнивать рано",
                f"Сделок {s['n']}, в прошлом периоде {p['n']}: нужно хотя бы по "
                f"{MIN_TRADES}, иначе разница может быть случайной.",
            )
        )
    elif t <= -WORSE_T:
        out.append(
            _find(
                "bad",
                "trade",
                "Торгует хуже, и это не случайность",
                f"Средняя сделка {s['avg']:+.2f} $ против {p['avg']:+.2f} $ в прошлом "
                "периоде. Ниже видно, что изменилось.",
            )
        )
    elif t >= WORSE_T:
        out.append(
            _find(
                "ok",
                "trade",
                "Торгует лучше прежнего",
                f"Средняя сделка {s['avg']:+.2f} $ против {p['avg']:+.2f} $.",
            )
        )
    else:
        out.append(
            _find(
                "info",
                "trade",
                "Хуже или лучше не стало",
                f"Средняя сделка {s['avg']:+.2f} $, было {p['avg']:+.2f} $: такая "
                "разница бывает и случайно.",
            )
        )
    if s["pnl"] < 0:
        gross = s["pnl"] + s["fees"]
        if gross >= 0:
            text = f"Без комиссий было бы {gross:+.2f} $: весь минус — это комиссии."
        else:
            text = f"Из {-s['pnl']:.2f} $ минуса комиссии — {s['fees']:.2f} $."
        worst = by_exit[0] if by_exit and by_exit[0]["pnl"] < 0 else None
        if worst:
            text += f" Больше всего потеряно на выходах «{{exit:{worst['name']}}}»: {worst['pnl']:.2f} $, сделок {worst['n']}."
        out.append(_find("warn", "trade", f"Период в минусе: {s['pnl']:.2f} $", text))
    return out


def ai_stats(calls: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Сколько раз спросили, сколько ответов пришло и сколько в них выдумок."""
    status = Counter(str(c.get("status")) for c in calls)
    why: Counter[str] = Counter()
    for c in calls:
        for d in c.get("dropped") or []:
            why.update(str(w).split(":")[0] for w in d.get("why") or [])
    ok = status.get("ok", 0)
    broken = status.get("bad_format", 0)
    wrong = sum(1 for c in calls if c.get("status") == "ok" and c.get("dropped"))
    return {
        "calls": len(calls),
        "ok": ok,
        "bad_format": broken,
        "answers_with_errors": wrong,
        "failed": len(calls) - ok - broken,
        "fails": {
            k: n for k, n in status.most_common() if k not in ("ok", "bad_format")
        },
        "why": dict(why.most_common()),
        "tokens": sum(int((c.get("tokens") or {}).get("total") or 0) for c in calls),
    }


def _ai(a: Dict[str, Any], ai_mode: bool) -> List[Dict[str, str]]:
    if not a["calls"]:
        text = (
            "Режим с AI включён, но за период ни одного запроса: проверьте ключ."
            if ai_mode
            else "Сейчас решают стратегии, AI не спрашивали."
        )
        title = "AI не отвечал" if ai_mode else "AI не участвовал"
        return [_find("warn" if ai_mode else "info", "ai", title, text)]
    out = []
    answered = a["ok"] + a["bad_format"]
    lies = a["bad_format"] + a["answers_with_errors"]
    if answered and lies / answered > 0.1:
        out.append(
            _find(
                "bad" if lies / answered > 0.3 else "warn",
                "ai",
                f"AI ошибается в ответах: {lies} из {answered}",
                "Выдуманные монеты и цены, стоп не с той стороны или сломанный формат. Бот "
                "такие ответы отбрасывает. Подробности — в журнале AI.",
            )
        )
    elif answered:
        out.append(
            _find(
                "ok", "ai", "Ответы AI в порядке", f"С ошибками {lies} из {answered}."
            )
        )
    if a["failed"]:
        names = ", ".join(f"{{ai:{k}}} — {n}" for k, n in list(a["fails"].items())[:3])
        out.append(
            _find(
                "warn" if a["failed"] > a["ok"] else "info",
                "ai",
                f"AI не ответил {a['failed']} раз из {a['calls']}",
                names + ".",
            )
        )
    return out


def diagnose(
    days: int,
    records: Sequence[Dict[str, Any]],
    trades: Sequence[Dict[str, Any]],
    calls: Sequence[Dict[str, Any]],
    changes: Sequence[Dict[str, Any]],
    ai_mode: bool = False,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Разбор периода.

    :param records: Журнал решений (хотя бы за период).
    :param trades: Закрытые сделки за два периода: pnl, fees, strategy, reason, closed.
    :param calls: Журнал AI за период.
    :param changes: История настроек: {ts, changes: [{label, old, new}]}.
    """
    now = now or datetime.now(timezone.utc)
    start, earlier = now - timedelta(days=days), now - timedelta(days=2 * days)
    cur = [t for t in trades if _at(t["closed"]) >= start]
    prev = [t for t in trades if earlier <= _at(t["closed"]) < start]
    recs = [r for r in records if r.get("ts")]
    inside = [r for r in recs if _at(r["ts"]) >= start]

    gaps = silence(recs, start, now)
    lost = sum(g["s"] for g in gaps)
    born = min((_at(r["ts"]) for r in recs), default=now)
    lived = max((now - max(start, born)).total_seconds(), 1.0)
    crashes = [
        r for r in inside if r.get("kind") == "lifecycle" and r.get("event") == "crash"
    ]
    found: List[Dict[str, str]] = []
    if not recs:
        found.append(_find("bad", "bot", "Бот ничего не писал", "Журнал решений пуст."))
    elif gaps:
        longest = max(gaps, key=lambda g: g["s"])
        found.append(
            _find(
                "bad" if lost / lived > 0.2 else "warn",
                "bot",
                f"Бот молчал {_hours(lost)}: работал {1 - lost / lived:.0%} времени",
                f"Дольше всего — {_hours(longest['s'])}: {longest['why']}.",
            )
        )
    else:
        found.append(_find("ok", "bot", "Бот работал без перерывов", ""))
    if crashes:
        found.append(
            _find(
                "warn",
                "bot",
                f"Падений: {len(crashes)}",
                f"Бот поднимался сам. Последняя ошибка: {crashes[-1].get('reason')}",
            )
        )
    by_exit = split_by(cur, "reason", first_word=True)
    found += _trading(cur, prev, by_exit)
    ai = ai_stats(calls)
    found += _ai(ai, ai_mode)

    line: List[Dict[str, Any]] = [
        {
            "at": g["from"].isoformat(),
            "kind": "gap",
            "text": f"Молчал {_hours(g['s'])}: {g['why']}",
        }
        for g in gaps
    ]
    for r in inside:
        if r.get("kind") == "run_config" and r.get("event") != "switch":
            line.append({"at": r["ts"], "kind": "start", "text": "Бот запущен"})
        elif r.get("kind") == "lifecycle":
            crash = r.get("event") == "crash"
            text = (
                f"Упал и перезапускается: {r.get('reason')}"
                if crash
                else "Бот " + STOP_TEXT.get(str(r.get("reason")), "остановлен")
            )
            line.append(
                {"at": r["ts"], "kind": "crash" if crash else "stop", "text": text}
            )
    for c in changes:
        at = datetime.fromtimestamp(float(c.get("ts") or 0), timezone.utc)
        if at >= start:
            what = "; ".join(
                f"{x.get('label')}: {x.get('old')} → {x.get('new')}"
                for x in c.get("changes") or []
            )
            line.append({"at": at.isoformat(), "kind": "setting", "text": what[:300]})
    line.sort(key=lambda x: _at(x["at"]), reverse=True)

    return {
        "days": days,
        "findings": found,
        "timeline": line[:TIMELINE],
        "uptime": round(max(0.0, 1 - lost / lived), 3) if recs else 0.0,
        "trade": {
            "now": trade_stats(cur),
            "prev": trade_stats(prev),
            "by_exit": by_exit[:6],
            "by_strategy": split_by(cur, "strategy")[:6],
        },
        "ai": ai,
    }
