// Кабинет: кто вошёл, счёт, ключ биржи, безопасность, уведомления, люди.
// Здесь всё про человека и его деньги; поведение бота — во вкладке «Стратегия».

import { useEffect, useState, type ReactNode } from "react";
import { ArrowClockwise, ArrowsLeftRight, CalendarBlank, DeviceMobile, GlobeHemisphereWest, IdentificationBadge, Key, Layout, Laptop, Lock, Robot, ShieldCheck, ShieldWarning, SignOut } from "@phosphor-icons/react";

import { EP } from "../api/endpoints";
import { Seg, useArm } from "../components/controls";
import { Icon } from "../components/icon";
import { IRow } from "../components/irow";
import { Skel } from "../components/motion";
import { api, isMock } from "../lib/api";
import { fmtN, tone, usd } from "../lib/format";
import * as platform from "../lib/platform";
import type { CabPane, Session } from "../lib/types";
import { useStore } from "../store";
import { actions } from "../store/actions";

import { AlertsCard } from "./settings/alerts";
import { AccountSwitch } from "./settings/connections";
import { KeyLine, Keys } from "./settings/keys";
import { PeopleCard, day } from "./settings/people";
import { isoDay } from "./terminal/equity";
import { UiSwitch } from "./uimode";

const ME_MS = 30_000;

/** Имя для меню и шапки: из приглашения или из Telegram. */
export function useWho(): { name: string; nick: string; role: string; photo: string | null } {
  const me = useStore((s) => s.me);
  const p = useStore((s) => s.profile);
  const guest = me?.role === "member";
  return {
    name: (guest && me?.name) || p?.name || "Владелец",
    nick: p?.username ? `@${p.username}` : "",
    role: guest ? (me?.until ? `до ${day(me.until)}` : "гость") : "админ",
    photo: p?.photo ?? null,
  };
}

export function Avatar({ size }: { size: number }) {
  const { name, photo } = useWho();
  return (
    <span className="ava" style={{ width: size, height: size, fontSize: Math.round(size * 0.42) }} aria-hidden="true">
      {photo ? <img src={photo} alt="" width={size} height={size} /> : [...name][0]?.toUpperCase()}
    </span>
  );
}

function Who() {
  const w = useWho();
  return (
    <header className="cab-who">
      <Avatar size={64} />
      <div>
        <h1>{w.name}</h1>
        <p>{[w.nick, w.role].filter(Boolean).join(" · ")}</p>
      </div>
    </header>
  );
}

const Card = ({ title, children }: { title?: string; children: ReactNode }) => (
  <article className="card">
    {title && (
      <div className="card-h">
        <h2>{title}</h2>
      </div>
    )}
    {children}
  </article>
);

/** «Выйти» на этом устройстве. В MiniApp вход — сам Telegram, выходить некуда. */
function Leave() {
  const [armed, arm] = useArm();
  if (platform.kind === "miniapp" || !platform.getToken()) return null;
  return (
    <button className={`btn cab-out${armed ? " armed" : ""}`} type="button" onClick={() => arm() && void useStore.getState().logout()}>
      <SignOut aria-hidden="true" />
      {armed ? "Точно выйти?" : "Выйти"}
    </button>
  );
}

// ── Обзор ─────────────────────────────────────────────────────────────────────

function Overview() {
  const balance = useStore((s) => s.balance);
  const today = useStore((s) => s.daily.find((r) => r.date === isoDay(new Date()))?.net ?? 0);
  const month = useStore((s) => s.metrics["30d"]);
  const loadMetrics = useStore((s) => s.loadMetrics);
  const [key, setKey] = useState<string | null>(null);
  useEffect(() => {
    void loadMetrics("30d").catch(() => undefined);
  }, [loadMetrics]);
  return (
    <>
      <div className="cab-sum">
        <div>
          <small>Баланс</small>
          <b className="num">${fmtN(balance)}</b>
        </div>
        <div>
          <small>Сегодня</small>
          <b className={`num ${tone(today)}`}>{usd(today)}</b>
        </div>
        <div>
          <small>За 30 дней</small>
          <b className={`num ${month ? tone(month.net) : ""}`}>{month ? usd(month.net) : "—"}</b>
        </div>
      </div>
      <Card>
        <AccountSwitch openKey={setKey} />
        <IRow icon={<Layout />} title="Вид приложения" tip="«Простой» — главное простыми словами. «Профи» — все настройки и схема решений. Это вид на этом устройстве, работу бота он не меняет.">
          <UiSwitch />
        </IRow>
      </Card>
      <Leave />
      <Keys open={key} setOpen={setKey} only={[]} />
    </>
  );
}

// ── Биржа ─────────────────────────────────────────────────────────────────────

function Exchange() {
  const item = useStore((s) => s.secrets?.find((x) => x.service === "bybit"));
  const note = useStore((s) => s.secretsNote);
  const [armed, arm] = useArm();
  const [busy, setBusy] = useState(false);
  const f = item?.facts;
  const check = async () => {
    setBusy(true);
    await actions.checkSecret("bybit");
    setBusy(false);
  };
  return (
    <Card>
      {item ? <KeyLine service="bybit" /> : <p className="note-soon">{note || "Ключи недоступны."}</p>}
      {f ? (
        <>
          <IRow
            icon={f.withdraw ? <ShieldWarning /> : <ShieldCheck />}
            tone={f.withdraw ? "bad" : "ok"}
            title="Право вывода"
            sub={f.withdraw ? "включено: замените ключ, бот такой не примет" : "выключено: с этим ключом деньги не вывести"}
          />
          <IRow icon={<ArrowsLeftRight />} tone={f.trade ? "ok" : "warn"} title="Право торговли" sub={f.trade ? "есть" : "нет: ключ только для чтения"} />
          <IRow
            icon={<GlobeHemisphereWest />}
            tone={f.ip_bound ? "ok" : undefined}
            title="Привязка к адресу"
            sub={f.ip_bound ? "ключ работает только с указанного адреса" : "нет: украденный ключ сработает откуда угодно"}
            tip="Адрес указывают на Bybit при создании ключа. Привязать надёжно можно, когда бот на сервере: у домашнего интернета адрес меняется."
          />
          {f.until && <IRow icon={<CalendarBlank />} title="Срок ключа" sub={`до ${f.until.split("-").reverse().join(".")}`} tip="Ключ без привязки к адресу Bybit выключает через три месяца." />}
        </>
      ) : (
        item?.fields.some((x) => x.set) && (
          <IRow icon={<ShieldCheck />} title="Права ключа" sub="спросим у Bybit: вывод, торговля, срок">
            <button className="btn" type="button" disabled={busy} onClick={() => void check()}>
              {busy ? "Проверяю…" : "Проверить"}
            </button>
          </IRow>
        )
      )}
      <IRow icon={<ArrowClockwise />} title="Перезапуск бота" sub="нужен после смены любых ключей">
        <button className={`btn${armed ? " armed" : ""}`} type="button" onClick={() => arm() && void actions.restart()}>
          {armed ? "Точно?" : "Перезапустить"}
        </button>
      </IRow>
    </Card>
  );
}

// ── Безопасность ──────────────────────────────────────────────────────────────

function Pin() {
  const server = useStore((s) => s.secrets?.find((x) => x.service === "server"));
  const [key, setKey] = useState<string | null>(null);
  if (!server) return null;
  const set = server.fields.some((f) => f.env === "TRADING_MODE_PIN" && f.set);
  return (
    <>
      <Card>
        <IRow icon={<Lock />} tone={set ? "ok" : "warn"} title="PIN для Live" sub={set ? "задан: без него реальные деньги не включить" : "не задан: перейти на Live нельзя"}>
          <button className="btn" type="button" onClick={() => setKey("server")}>
            {set ? "Сменить" : "Задать"}
          </button>
        </IRow>
      </Card>
      <Keys open={key} setOpen={setKey} only={[]} />
    </>
  );
}

const when = (ts: number): string => `${day(ts)}, ${new Date(ts * 1000).toTimeString().slice(0, 5)}`;

function Devices() {
  const [rows, setRows] = useState<Session[] | null>(null);
  const [gone, setGone] = useState(false);
  const [armed, arm] = useArm();
  const act = useStore((s) => s.act);
  const load = () =>
    api<Session[]>("GET", EP.authSessions)
      .then(setRows)
      .catch(() => setGone(true));
  useEffect(() => {
    void load();
  }, []);
  // Вход не настроен (приложение открыто только на этом компьютере) — устройств нет.
  if (gone) return null;
  return (
    <Card title="Где выполнен вход">
      {!rows ? (
        <Skel rows={2} label="Загружаю устройства" />
      ) : (
        rows.map((s) => (
          <IRow key={s.id} icon={/iPhone|iPad|Android/.test(s.device) ? <DeviceMobile /> : <Laptop />} tone={s.current ? "ok" : undefined} title={s.device} sub={`вход ${when(s.at)}${s.current ? " · это устройство" : ""}`}>
            {!s.current && (
              <button className="btn" type="button" onClick={() => void act(() => api("DELETE", EP.authSession(s.id)), "Вход закрыт").then(load)}>
                Закрыть
              </button>
            )}
          </IRow>
        ))
      )}
      <IRow icon={<SignOut />} title="Все устройства" sub="и это тоже: войдёте заново через Telegram">
        <button className={`btn danger${armed ? " armed" : ""}`} type="button" onClick={() => arm() && void useStore.getState().logout(true)}>
          {armed ? "Точно?" : "Выйти везде"}
        </button>
      </IRow>
    </Card>
  );
}

// ── Кабинет админа ────────────────────────────────────────────────────────────

const PANES: [CabPane, string][] = [
  ["main", "Обзор"],
  ["exchange", "Биржа"],
  ["safety", "Безопасность"],
  ["alerts", "Уведомления"],
  ["people", "Люди"],
];

export function Cabinet() {
  const pane = useStore((s) => s.cab);
  const open = useStore((s) => s.openCabinet);
  const people = useStore((s) => Boolean(s.people));
  const panes = PANES.filter(([id]) => id !== "people" || people);
  return (
    <section className="view enter cabinet" aria-label="Кабинет">
      <Who />
      <Seg className="cab-tabs" value={pane} options={panes} onChange={open} label="Разделы кабинета" />
      <div className="cab-b" key={pane}>
        {pane === "main" && <Overview />}
        {pane === "exchange" && <Exchange />}
        {pane === "safety" && (
          <>
            <Pin />
            <Devices />
          </>
        )}
        {pane === "alerts" && <AlertsCard />}
        {pane === "people" && <PeopleCard />}
      </div>
    </section>
  );
}

// ── Кабинет приглашённого: своего бота пока нет, чужого сервер не показывает ──

export function GuestCabinet() {
  const me = useStore((s) => s.me);
  const [pane, setPane] = useState<"main" | "safety">("main");
  useEffect(() => {
    if (isMock) return;
    // Доступ закрыли — кабинет закроется сам, не дожидаясь обновления страницы.
    const t = setInterval(() => void useStore.getState().checkMe(), ME_MS);
    return () => clearInterval(t);
  }, []);
  return (
    <main className="guest">
      <div className="brand">
        {Icon.logo}
        BitbotBY
      </div>
      <section className="cabinet" aria-label="Кабинет">
        <Who />
        <Seg
          className="cab-tabs"
          value={pane}
          options={[
            ["main", "Обзор"],
            ["safety", "Безопасность"],
          ]}
          onChange={setPane}
          label="Разделы кабинета"
        />
        <div className="cab-b" key={pane}>
          {pane === "main" ? (
            <>
              <Card>
                <IRow icon={<IdentificationBadge />} tone="ok" title="Доступ" sub={me?.until ? `открыт до ${day(me.until)}` : "открыт без срока"} />
                <IRow icon={<Robot />} title="Ваш бот" sub="ещё не подключён, его готовит админ" />
                <IRow icon={<Key />} title="Ваш ключ биржи" sub="понадобится, когда бот будет готов, и только без права вывода" />
                <IRow icon={<ShieldCheck />} title="Начало в Paper" sub="сначала виртуальные деньги, настоящие включаете вы сами" />
              </Card>
              <Leave />
            </>
          ) : (
            <Devices />
          )}
        </div>
      </section>
    </main>
  );
}
