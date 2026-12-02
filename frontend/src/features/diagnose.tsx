// «Что с ботом» — почему молчал, почему торгует хуже, где ошибается AI; и журнал AI: что спросили,
// что ответил и что бот из ответа отбросил (bitbot.ops.diagnose, bitbot.storage.ai_log).

import { CaretDown, CheckCircle, ClockCounterClockwise, Info, Power, SlidersHorizontal, Stethoscope, WarningCircle, WarningOctagon, Lightning, Moon } from "@phosphor-icons/react";
import { useEffect, useState } from "react";

import { EP } from "../api/endpoints";
import { api } from "../lib/api";
import { base, exitReason, plural } from "../lib/format";
import type { AiLogFull, AiLogRow, Diagnosis } from "../lib/types";
import { useStore } from "../store";
import { Seg } from "../components/controls";
import { More } from "../components/more";
import { Skel } from "../components/motion";
import { Q } from "../components/tooltip";
import { Avatar, STATUS } from "./chainops";

const LEVEL: Record<string, JSX.Element> = {
  ok: <CheckCircle weight="fill" />,
  info: <Info weight="fill" />,
  warn: <WarningCircle weight="fill" />,
  bad: <WarningOctagon weight="fill" />,
};
const LINE: Record<string, JSX.Element> = {
  gap: <Moon weight="fill" />,
  start: <Power weight="bold" />,
  stop: <Power weight="bold" />,
  crash: <Lightning weight="fill" />,
  setting: <SlidersHorizontal weight="bold" />,
};
const PERIODS = [
  [1, "Сутки"],
  [7, "Неделя"],
  [30, "Месяц"],
] as const;

/** Что бот нашёл в ответе AI неправильного — словами. */
const WHY: Record<string, string> = {
  unknown_symbol: "монета, о которой не спрашивали",
  entry_off_snapshot: "выдуманная цена входа",
  sl_tp_wrong_side: "стоп или цель не с той стороны",
  unknown_fields: "лишние поля",
  missing: "не хватает полей",
  bad_action: "непонятное действие",
  bad_confidence: "уверенность вне 0–100%",
  bad_entry: "цена входа — не число",
  bad_stop_loss: "стоп — не число",
  bad_take_profit: "цель — не число",
  bad_reasoning: "объяснение не по форме",
  not_object: "ответ не по форме",
};
const whyText = (code: string) => WHY[code.split(":")[0]] ?? code;

/** {exit:sl} и {ai:rate_limit} в тексте разбора — теми же словами, что и везде в приложении. */
export const words = (s: string) => s.replace(/\{(exit|ai):([^}]*)\}/g, (_, kind: string, v: string) => (kind === "exit" ? exitReason(v) || v || "без причины" : (STATUS[v]?.[1] ?? v)));

const when = (iso: string) => new Date(iso).toLocaleString("ru-RU", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

export function DiagnoseCard() {
  const [days, setDays] = useState<1 | 7 | 30>(7);
  const [d, setD] = useState<Diagnosis | null>(null);
  const [err, setErr] = useState("");
  const [open, setOpen] = useState(false);
  useEffect(() => {
    let alive = true;
    setErr("");
    api<Diagnosis>("GET", EP.diagnose(days))
      .then((v) => alive && setD(v))
      .catch((e: Error) => alive && setErr(e.message));
    return () => {
      alive = false;
    };
  }, [days]);
  return (
    <article className="card diag" aria-busy={!d || d.days !== days}>
      <div className="card-h">
        <h2>
          <Stethoscope className="h-ico" />
          Что с ботом
        </h2>
        <Q tip="Разбор по записям самого бота: простои и падения, торговля против такого же прошлого периода, ответы AI. «Хуже» пишем, только когда разницу нельзя объяснить случайностью." />
        <Seg className="sm sp" value={days} options={PERIODS} onChange={setDays} label="Период разбора" />
      </div>
      {err ? (
        <p className="note-soon down">{err}</p>
      ) : !d ? (
        <Skel rows={4} label="Разбираю записи бота" />
      ) : (
        <>
          <ul className={`diag-l${d.days === days ? "" : " old"}`}>
            {d.findings.map((f) => (
              <li key={f.title} className={f.level}>
                {LEVEL[f.level]}
                <span>
                  <b>{f.title}</b>
                  {f.text && <small>{words(f.text)}</small>}
                </span>
              </li>
            ))}
          </ul>
          {d.timeline.length > 0 && (
            <More icon={<ClockCounterClockwise />} title="Что происходило" sub={`${d.timeline.length} ${plural(d.timeline.length, ["событие", "события", "событий"])}: запуски, простои, смена настроек`} open={open} onToggle={() => setOpen(!open)}>
              <ol className="diag-t">
                {d.timeline.map((x, i) => (
                  <li key={i} className={x.kind}>
                    {LINE[x.kind]}
                    <time>{when(x.at)}</time>
                    <span>{x.text}</span>
                  </li>
                ))}
              </ol>
            </More>
          )}
        </>
      )}
    </article>
  );
}

/** Одна строка журнала: сам ответ приходит, только когда её раскрыли. */
function AiCall({ r, name }: { r: AiLogRow; name: string }) {
  const [open, setOpen] = useState(false);
  const [full, setFull] = useState<AiLogFull | null>(null);
  const [err, setErr] = useState("");
  const bad = r.dropped?.length ?? 0;
  const ok = r.status === "ok";
  const [cls, text] = ok ? (bad ? ["warn", `ошибок в ответе: ${bad}`] : ["ok", "ответил"]) : r.status === "bad_format" ? ["bad", "сломанный ответ"] : (STATUS[r.status] ?? ["warn", r.status]);
  const toggle = () => {
    setOpen(!open);
    if (!full && !open) api<AiLogFull>("GET", EP.aiLogRecord(r.id)).then(setFull).catch((e: Error) => setErr(e.message));
  };
  return (
    <li className={`ail${open ? " open" : ""}`}>
      <button type="button" aria-expanded={open} onClick={toggle}>
        <Avatar id={r.provider} name={name} />
        <span className="ail-t">
          <b>{name}</b>
          <small>
            {when(r.ts)} · {r.symbols?.length ?? 0} {plural(r.symbols?.length ?? 0, ["монета", "монеты", "монет"])}
            {ok && ` · сигналов ${r.signals?.length ?? 0}`}
          </small>
        </span>
        <span className={`pill ${cls === "bad" ? "down" : cls}`}>{text}</span>
        <CaretDown className="ail-c" weight="bold" aria-hidden="true" />
      </button>
      {open && (
        <div className="ail-b">
          {bad > 0 && (
            <ul className="ail-d">
              {r.dropped!.map((d, i) => (
                <li key={i}>
                  <b>{d.symbol ? base(d.symbol) : "—"}</b> {d.why.map(whyText).join(", ")}
                </li>
              ))}
            </ul>
          )}
          {r.error && <p className="note-soon down">{r.error}</p>}
          {err ? (
            <p className="note-soon down">{err}</p>
          ) : !full ? (
            <Skel rows={2} label="Загружаю запись" />
          ) : (
            <>
              {full.answer && (
                <>
                  <h3>Что ответил</h3>
                  <pre className="job-out">{full.answer}</pre>
                </>
              )}
              <details className="sig-more">
                <summary>Что спросили</summary>
                <pre className="job-out">{full.prompt}</pre>
              </details>
            </>
          )}
        </div>
      )}
    </li>
  );
}

const FEW = 8;

export function AiLogCard() {
  const ai = useStore((s) => s.ai);
  const [rows, setRows] = useState<AiLogRow[] | null>(null);
  const [only, setOnly] = useState<"all" | "bad">("all");
  const [all, setAll] = useState(false);
  useEffect(() => {
    api<AiLogRow[]>("GET", EP.aiLog).then(setRows).catch(() => setRows([]));
  }, []);
  const name = (id: string) => ai?.providers.find((p) => p.id === id)?.name ?? id;
  const list = (rows ?? []).filter((r) => only === "all" || r.status !== "ok" || Boolean(r.dropped?.length));
  return (
    <article className="card">
      <div className="card-h">
        <h2>Журнал AI</h2>
        <Q tip="Каждый запрос к AI: что спросили, что он ответил и что бот отбросил. Здесь видно выдуманные монеты и цены. Хранится 30 дней, ключи скрыты." />
        {rows && rows.length > 0 && (
          <Seg
            className="sm sp"
            value={only}
            options={
              [
                ["all", "Все"],
                ["bad", "С ошибками"],
              ] as const
            }
            onChange={setOnly}
            label="Какие запросы показать"
          />
        )}
      </div>
      {!rows ? (
        <Skel rows={3} label="Загружаю журнал AI" />
      ) : !list.length ? (
        <p className="note-soon">{rows.length ? "Ошибок в ответах нет." : "Появится с первым запросом к AI."}</p>
      ) : (
        <ul className="ail-l">
          {(all ? list : list.slice(0, FEW)).map((r) => (
            <AiCall key={r.id} r={r} name={name(r.provider)} />
          ))}
        </ul>
      )}
      {list.length > FEW && (
        <button type="button" className="chip2 more" onClick={() => setAll(!all)}>
          {all ? "свернуть" : `ещё ${list.length - FEW}`}
        </button>
      )}
    </article>
  );
}
