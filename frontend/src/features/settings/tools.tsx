// Настройки: что менялось, сброс всего; копирование и вставка набора — в поиске параметров.

import { useState } from "react";
import { ArrowCounterClockwise, ClockCounterClockwise } from "@phosphor-icons/react";

import { api } from "../../lib/api";

import type { ConfigHistoryItem, ConfigValues, SettingDef } from "../../lib/types";
import { actions } from "../../store/actions";
import { useStore } from "../../store";
import { plural } from "../../lib/format";
import { IRow } from "../../components/irow";

import { fmtVal, sameVal } from "./params";
import { EP } from "../../api/endpoints";

// ── Журнал изменений, копирование и вставка набора настроек ─────────────────────

const when = (ts: number): string =>
  new Date(ts * 1000).toLocaleString("ru-RU", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** «История и сброс»: видна сразу на странице, в обоих режимах. */
export function HistoryCard() {
  const schema = useStore((s) => s.schema);
  const [hist, setHist] = useState<ConfigHistoryItem[] | null>(null);
  const [ask, setAsk] = useState(false);
  const [busy, setBusy] = useState(false);
  const [waiting, setWaiting] = useState(0); // сколько настроек вернётся после перезапуска
  const val = (key: string, v: unknown): string => {
    const d = schema.find((s) => s.key === key);
    return v === null || v === undefined ? "—" : d ? fmtVal(d, v) : String(v);
  };
  const load = () => void api<ConfigHistoryItem[]>("GET", EP.configHistory).then(setHist).catch(() => setHist([]));
  const reset = async () => {
    setBusy(true);
    const r = await actions.resetConfig();
    setBusy(false);
    if (!r) return;
    setAsk(false);
    setWaiting(r.pending_restart.length);
    if (hist) load();
  };
  return (
    <article className="card" id="set-reset">
      <div className="card-h">
        <h2>История и сброс</h2>
      </div>
      <IRow icon={<ClockCounterClockwise />} title="Что менялось" tip="Последние 50 изменений настроек бота из приложения: что было и что стало.">
        <button className="btn" type="button" aria-expanded={hist !== null} onClick={() => (hist ? setHist(null) : load())}>
          {hist ? "Скрыть" : "Показать"}
        </button>
      </IRow>
      {hist && (
        <ul className="hist hist-box">
          {hist.length === 0 && <li className="empty">Из приложения пока ничего не меняли.</li>}
          {hist.map((h) => (
            <li key={h.ts}>
              <time>{when(h.ts)}</time>
              <div>
                {h.changes.map((c) => (
                  <p key={c.key}>
                    <b>{c.label}</b>: {val(c.key, c.old)} → {val(c.key, c.new)}
                  </p>
                ))}
              </div>
            </li>
          ))}
        </ul>
      )}
      <IRow icon={<ArrowCounterClockwise />} title="Сбросить все настройки" tip="Вернёт бота к начальным настройкам. Ключи, люди, история сделок, обученные модели и счёт Paper или Live останутся.">
        <button className="btn danger" type="button" aria-expanded={ask} onClick={() => setAsk(!ask)}>
          Сбросить…
        </button>
      </IRow>
      {ask && (
        <div className="confirm-box">
          <span>
            <b>Вернутся к начальным:</b> кто решает, профиль монет (Блючипы), риск и защита, стратегии, списки монет и каналов, уведомления.
          </span>
          <span>
            <b>Не изменятся:</b> ключи, люди, сделки, модели, счёт Paper или Live, доля счёта в Live, Testnet. Отменить сброс нельзя.
          </span>
          <div className="btn-row">
            <button className="btn" type="button" onClick={() => setAsk(false)}>
              Отмена
            </button>
            <button className="btn danger" type="button" disabled={busy} onClick={() => void reset()}>
              Да, сбросить всё
            </button>
          </div>
        </div>
      )}
      {waiting > 0 && (
        <div className="confirm-box">
          <span>
            Сброшено. Ещё {waiting} {plural(waiting, ["настройка вернётся", "настройки вернутся", "настроек вернутся"])} после перезапуска бота.
          </span>
          <div className="btn-row">
            <button className="btn primary" type="button" onClick={() => void actions.restart().then((ok) => ok && setWaiting(0))}>
              Перезапустить бота
            </button>
          </div>
        </div>
      )}
    </article>
  );
}

export function SettingsTools({ schema, config, onImport }: { schema: SettingDef[]; config: ConfigValues; onImport: (v: Record<string, unknown>) => void }) {
  const say = useStore((s) => s.say);
  const [paste, setPaste] = useState<string | null>(null);
  const [err, setErr] = useState("");
  // Набор — только то, что вы поменяли: значения по умолчанию и «только .env» не копируются.
  const mine = () =>
    Object.fromEntries(schema.filter((d) => !d.readonly && config[d.key] && !sameVal(config[d.key].value, d.default)).map((d) => [d.key, config[d.key].value]));
  const copy = async () => {
    const text = JSON.stringify(mine(), null, 2);
    try {
      await navigator.clipboard.writeText(text);
      say(`Скопировано настроек: ${Object.keys(mine()).length}`);
    } catch {
      setPaste(text);
      say("Не удалось скопировать — набор показан ниже, скопируйте вручную.");
    }
  };
  const doImport = () => {
    try {
      const v = JSON.parse(paste ?? "");
      if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error();
      const known = Object.keys(v).filter((k) => schema.some((d) => d.key === k && !d.readonly));
      onImport(Object.fromEntries(known.map((k) => [k, v[k]])));
      setErr("");
      setPaste(null);
      say(`Загружено в форму: ${known.length}. Проверьте и нажмите «Применить».`);
    } catch {
      setErr("Это не набор настроек: вставьте JSON, скопированный из приложения.");
    }
  };

  return (
    <article className="card">
      <div className="card-h">
        <h2>Набор настроек</h2>
      </div>
      <div className="btn-row">
        <button className="btn" type="button" onClick={() => void copy()}>
          Скопировать мои настройки
        </button>
        <button className="btn" type="button" onClick={() => setPaste(paste === null ? "" : null)}>
          Вставить набор…
        </button>
      </div>
      {paste !== null && (
        <div className="paste">
          <textarea className="inp" rows={6} spellCheck={false} aria-label="Набор настроек (JSON)" value={paste} onChange={(e) => setPaste(e.target.value)} />
          {err && <p className="err">{err}</p>}
          <button className="btn primary" type="button" disabled={!paste.trim()} onClick={doImport}>
            Загрузить в форму
          </button>
        </div>
      )}
    </article>
  );
}
