// Настройки → Основное: часы торговли и списки монет (принудительные, исключённые).

import { useEffect, useState, type FormEvent } from "react";

import { inHours } from "../../lib/idle";
import type { SecretItem } from "../../lib/types";
import { actions } from "../../store/actions";
import { useStore } from "../../store";
import { Bank, Clock, Globe, ListPlus, Moon, SunHorizon } from "@phosphor-icons/react";
import { Coin } from "../../components/coin";

import { Tiles } from "../../components/irow";
import { More } from "../../components/more";
import { Q } from "../../components/tooltip";
import { cfg } from "../bots";

const HOURS = [
  ["", "24/7", <Clock />],
  ["1-10", "Азия", <SunHorizon />],
  ["8-20", "Европа", <Globe />],
  ["14-22", "США", <Bank />],
  ["22-6", "Ночь", <Moon />],
] as const;

/** Живёт в узле «Сканер» вкладки «Бот». */
export function HoursCard() {
  const hours = useStore((s) => cfg<string>(s.config, "TRADING_HOURS", ""));
  const [now, setNow] = useState(new Date());
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 60_000);
    return () => clearInterval(t);
  }, []);
  const on = (i: number) => inHours(hours, i);
  const h = now.getUTCHours();
  const custom = !HOURS.some(([v]) => v === hours);
  return (
    <article className="card">
      <div className="card-h">
        <h2>Часы торговли</h2>
        <Q tip="Бот открывает новые сделки только в эти часы (UTC). Открытые позиции сопровождаются круглосуточно." />
        <span className="label sp">
          сейчас {String(h).padStart(2, "0")}:{String(now.getUTCMinutes()).padStart(2, "0")} UTC
        </span>
      </div>
      <Tiles value={custom ? null : hours} options={HOURS} onChange={(v) => void actions.patchConfig({ TRADING_HOURS: v })} label="Часы торговли" />
      {custom && <p className="note-soon" style={{ marginTop: 8 }}>Свой диапазон: {hours} UTC (задаётся в расширенных параметрах).</p>}
      <div className="hours-bar">
        {Array.from({ length: 24 }, (_, i) => (
          <i key={i} className={`${on(i) ? "on" : ""}${i === h ? " now" : ""}`} title={`${String(i).padStart(2, "0")}:00 UTC`} />
        ))}
      </div>
      <div className="hours-axis">
        <span>00</span>
        <span>06</span>
        <span>12</span>
        <span>18</span>
        <span>24 UTC</span>
      </div>
    </article>
  );
}

export const STATUS: Record<SecretItem["status"], [string, string]> = {
  ok: ["ok", "работает"],
  warn: ["warn", "есть проблема"],
  bad: ["bad", "не работает"],
  unset: ["", "не настроен"],
  unchecked: ["", "не проверен"],
};

const LIST_NAME = { forced: "Всегда сканировать", excluded: "Исключить из скана" } as const;

/** Складка внизу «Какие монеты берём»: нужна редко. */
export function OwnLists() {
  const symbols = useStore((s) => s.symbols);
  const [open, setOpen] = useState(false);
  const { forced, excluded } = symbols;
  const sub = [forced.length && `всегда: ${forced.length}`, excluded.length && `исключены: ${excluded.length}`].filter(Boolean).join(" · ") || "добавить или исключить монету вручную";
  return (
    <More icon={<ListPlus weight="bold" />} title="Свои списки" sub={sub} open={open} onToggle={() => setOpen(!open)}>
      <p className="note-soon">«Всегда сканировать» — бот смотрит эти монеты каждый цикл, даже если они не прошли отбор. «Исключить» — никогда не откроет по ним сделку.</p>
      {(["forced", "excluded"] as const).map((l) => (
        <SymbolList key={l} list={l} items={symbols[l]} />
      ))}
      {symbols.builtin?.length ? (
        <div className="symlist">
          <h3>
            Исключены всегда <span className="pill">{symbols.builtin.length}</span>{" "}
            <Q tip="Стейблкоины: их цена привязана к доллару, торговать нечем. Бот не сканирует их никогда, это встроено." />
          </h3>
          <div className="syms">
            {symbols.builtin.map((b) => (
              <span className="sym ro" key={b}>
                <Coin symbol={`${b}/USDT`} className="sym-coin" />
                {b}
              </span>
            ))}
          </div>
        </div>
      ) : null}
    </More>
  );
}

function SymbolList({ list, items }: { list: "forced" | "excluded"; items: string[] }) {
  const symbols = useStore((s) => s.symbols);
  const [err, setErr] = useState("");
  const other = list === "forced" ? "excluded" : "forced";
  const save = (next: string[], otherNext = symbols[other]) =>
    actions.putSymbols({ ...symbols, [list]: next, [other]: otherNext } as typeof symbols);
  const add = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    const v = String(new FormData(form).get("t") ?? "")
      .trim()
      .toUpperCase()
      .replace(/\/?USDT$/, "");
    if (!/^[A-Z0-9]{2,10}$/.test(v)) return setErr("Введите тикер из 2–10 латинских букв или цифр, например PEPE.");
    const sym = `${v}/USDT`;
    if (items.includes(sym)) return setErr(`${v} уже в этом списке.`);
    setErr("");
    if (
      await save(
        [...items, sym],
        symbols[other].filter((s) => s !== sym),
      )
    )
      form.reset();
  };
  return (
    <div className="symlist">
      <h3>
        {LIST_NAME[list]} <span className="pill">{items.length}</span>
      </h3>
      <div className="syms">
        {items.length ? (
          items.map((s) => (
            <span className="sym" key={s}>
              <Coin symbol={s} className="sym-coin" />
              {s.replace("/USDT", "")}
              <button type="button" aria-label={`Убрать ${s} из списка «${LIST_NAME[list]}»`} onClick={() => void save(items.filter((x) => x !== s))}>
                ✕
              </button>
            </span>
          ))
        ) : (
          <span className="muted" style={{ fontSize: 12 }}>
            Список пуст
          </span>
        )}
      </div>
      <form className="add" noValidate onSubmit={add}>
        <input className="inp" name="t" placeholder={list === "forced" ? "Тикер, например SOL" : "Тикер, например HYPE"} autoComplete="off" aria-label={`Добавить монету в «${LIST_NAME[list]}»`} />
        <button className={`btn${list === "forced" ? " primary" : ""}`} type="submit">
          {list === "forced" ? "Добавить" : "Исключить"}
        </button>
        {err && <span className="err">{err}</span>}
      </form>
    </div>
  );
}
