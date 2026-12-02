// Кабинет → Уведомления: бот, которому писать, тихие часы, уровни, cooldown тревог.

import { useState } from "react";

import { actions } from "../../store/actions";
import { useStore } from "../../store";
import type { ReactNode } from "react";
import { BellSimpleRinging, BellSimpleSlash, CalendarX, ChartLineDown, Lightning, MoonStars, Plug, SignIn, SignOut, Sparkle } from "@phosphor-icons/react";

import { Seg, Toggle } from "../../components/controls";
import { IRow } from "../../components/irow";
import { Q } from "../../components/tooltip";
import { cfg } from "../bots";
import { BotRules } from "../rules";
import { KeyLine } from "./keys";

// Тихие часы выбираются по местному времени, а бот хранит их в UTC (QUIET_HOURS).
const TZ = Math.round(-new Date().getTimezoneOffset() / 60);

const shiftHour = (h: number, by: number) => (((h + by) % 24) + 24) % 24;

const shiftRange = (r: string, by: number) => (r ? r.split("-").map((h) => shiftHour(Number(h), by)).join("-") : "");

const ALERT_ICON: Record<string, ReactNode> = {
  atr_spike: <Lightning />,
  drawdown: <ChartLineDown />,
  daily_limit: <CalendarX />,
  bot_stalled: <Plug />,
  new_signal: <Sparkle />,
  position_open: <SignIn />,
  position_close: <SignOut />,
};

const QUIET = [
  ["", "Без тишины"],
  ["23-8", "23–08"],
  ["0-7", "00–07"],
  ["22-9", "22–09"],
] as const;

/** Общий выключатель: в кабинете и в блоке Telegram на схеме — один и тот же. */
export function NotifyRow({ children }: { children?: ReactNode }) {
  const on = useStore((s) => cfg<boolean>(s.config, "TELEGRAM_NOTIFY", true));
  return (
    <IRow
      icon={on ? <BellSimpleRinging /> : <BellSimpleSlash />}
      title="Присылать уведомления"
      sub={on ? "бот пишет вам в Telegram" : "бот молчит, тревоги тоже не придут"}
      tone={on ? "ok" : undefined}
      tip="Выключено — бот не пишет в Telegram совсем. Остаются вход, приглашения и вопрос о сделке, если вы подтверждаете сделки вручную."
    >
      {children}
      <Toggle on={on} label="Присылать уведомления" onChange={(v) => void actions.patchConfig({ TELEGRAM_NOTIFY: v })} />
    </IRow>
  );
}

export function AlertsCard() {
  const on = useStore((s) => cfg<boolean>(s.config, "TELEGRAM_NOTIFY", true));
  const [freq, setFreq] = useState(false);
  const alerts = useStore((s) => s.alerts);
  const quietUtc = useStore((s) => cfg<string>(s.config, "QUIET_HOURS", ""));
  const quietLocal = shiftRange(quietUtc, TZ);
  const preset = QUIET.find(([v]) => v === quietLocal)?.[0] ?? null;
  return (
    <article className="card">
      <div className="card-h">
        <h2>Уведомления в Telegram</h2>
        <Q tip="Пауза не даёт одному и тому же уведомлению сыпаться чаще, чем раз в N минут." />
      </div>
      <KeyLine service="telegram" />
      <NotifyRow />
      <fieldset className="al-b" disabled={!on}>
      <div className="field">
        <div className="field-h">
          <span>
            <MoonStars /> Тихие часы, по вашему времени{" "}
            <Q tip="В эти часы приходят только тревоги с пометкой «приходит всегда». Сообщения о сделках и сигналах придут утром." />
          </span>
          {quietUtc && <span className="pill sp">{preset === null ? `свои: ${quietLocal.replace("-", "–")}` : `UTC ${quietUtc.replace("-", "–")}`}</span>}
        </div>
        <Seg className="full" value={preset} options={QUIET} label="Тихие часы" onChange={(v) => void actions.patchConfig({ QUIET_HOURS: shiftRange(v, -TZ) })} />
      </div>
      <div className="list-tgl">
        {alerts.map((a) => (
          <div key={a.kind}>
            {/* «Приходит всегда» нужна только тревогам: они пробивают тихие часы. */}
            <IRow icon={ALERT_ICON[a.kind] ?? <BellSimpleSlash />} title={a.label} sub={a.level === "critical" ? "приходит всегда" : undefined} tone={a.level === "critical" ? "warn" : undefined} off={!a.enabled}>
              <Toggle on={a.enabled} label={a.label} onChange={(on) => void actions.patchAlert(a.kind, { enabled: on })} />
            </IRow>
            {freq && (
            <label className="cool">
              <span>Не чаще раза в</span>
              <span className="numf">
                <input
                  key={a.cooldown_min}
                  type="number"
                  min="0"
                  max="1440"
                  step="1"
                  defaultValue={a.cooldown_min}
                  inputMode="numeric"
                  disabled={!a.enabled}
                  aria-label={`Пауза для «${a.label}», минут`}
                  onBlur={(e) => {
                    const v = Math.round(Number(e.target.value));
                    if (v !== a.cooldown_min) void actions.patchAlert(a.kind, { cooldown_min: v });
                  }}
                  onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
                />
                <span className="u">мин</span>
              </span>
              <span>{a.cooldown_min ? "" : "каждый раз"}</span>
            </label>
            )}
          </div>
        ))}
        <BotRules />
      </div>
      <button className="btn" type="button" style={{ marginTop: 8 }} aria-expanded={freq} onClick={() => setFreq(!freq)}>
        {freq ? "Скрыть частоту" : "Настроить частоту"}
      </button>
      </fieldset>
    </article>
  );
}
