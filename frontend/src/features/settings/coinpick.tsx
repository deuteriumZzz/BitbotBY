// «Какие монеты берём»: у каждого профиля свой отбор. Правка — черновик: сначала видно, какие монеты
// попадут по рынку прямо сейчас, потом «Сохранить».

import { ArrowCounterClockwise } from "@phosphor-icons/react";
import { useEffect, useState } from "react";

import { EP } from "../../api/endpoints";
import { api, command } from "../../lib/api";
import { base, fmtN, plural } from "../../lib/format";
import type { CoinPick, CoinPicks, CoinPreview, CoinRow } from "../../lib/types";
import { useStore } from "../../store";
import { actions } from "../../store/actions";
import { Coin } from "../../components/coin";
import { svg } from "../../components/icon";
import { IRow } from "../../components/irow";
import { Q } from "../../components/tooltip";

import { OwnLists } from "./trading";

const ICO = {
  // Список монет, сколько берём сверху
  n: svg(
    <>
      <circle cx="6" cy="5" r="2.2" fill="currentColor" />
      <circle cx="6" cy="12" r="2.2" fill="currentColor" />
      <circle cx="6" cy="19" r="2.2" />
      <path d="M12 5h8.5M12 12h8.5M12 19h4" />
    </>,
  ),
  // Деньги проходят через рынок: стрелки туда и обратно вокруг монеты
  volume: svg(
    <>
      <circle cx="12" cy="12" r="3.4" fill="currentColor" />
      <path d="M3.5 9a9 9 0 0 1 15-3.2M20.5 15a9 9 0 0 1-15 3.2" />
      <path d="M19 2.5v3.6h-3.6M5 21.5v-3.6h3.6" />
    </>,
  ),
  // Размах дня: от низа до верха
  range: svg(
    <>
      <path d="M4 3.5h16M4 20.5h16" />
      <path d="m7 15 3-5 3 3.5L17 7.5" />
    </>,
  ),
};

type Draft = Record<keyof CoinPick, string>;
const MLN = 1_000_000;
const text = (v: number) => (v ? String(+v.toFixed(3)).replace(".", ",") : "");
const toDraft = (p: CoinPick): Draft => ({
  n: String(p.n),
  min_volume: text(p.min_volume / MLN),
  max_volume: text(p.max_volume / MLN),
  min_range: text(p.min_range),
  max_range: text(p.max_range),
});
const num = (s: string) => (s.trim() ? Number(s.trim().replace(",", ".")) : 0);

/** Черновик → отбор; строка — что поправить. */
export function readDraft(d: Draft): CoinPick | string {
  const p: CoinPick = { n: num(d.n), min_volume: num(d.min_volume) * MLN, max_volume: num(d.max_volume) * MLN, min_range: num(d.min_range), max_range: num(d.max_range) };
  if (Object.values(p).some((v) => !Number.isFinite(v) || v < 0)) return "Нужны числа не меньше нуля.";
  if (!Number.isInteger(p.n) || p.n < 1 || p.n > 200) return "Число монет — от 1 до 200.";
  if (p.max_volume && p.min_volume >= p.max_volume) return "Оборот: «от» должно быть меньше «до».";
  if (p.max_range && p.min_range >= p.max_range) return "Движение: «от» должно быть меньше «до».";
  return p;
}
const same = (a: CoinPick, b: CoinPick) => (Object.keys(a) as (keyof CoinPick)[]).every((k) => Math.abs(a[k] - b[k]) < 1e-6);

const FEW = 20;

/** Кто сюда попадает — по тому, что это за монета, а не как она двигалась (bitbot.market.coin_classes). */
const WHO: Record<string, (n: number) => string> = {
  bluechip: (n) => `${n} крупнейших по капитализации, кроме мемов`,
  altcoin: () => "все остальные: не блючипы и не мемы",
  meme: () => "только мемы: и спокойные, и разогнанные",
};
const OUT_NAME: Record<string, string> = { bluechip: "блючипы", altcoin: "альткоины", meme: "мемы" };

function Chip({ c, out = false }: { c: CoinRow; out?: boolean }) {
  return (
    <span className={`sym cp-c${out ? " out" : ""}`} title={`${base(c.symbol)}: оборот $${fmtN(c.volume / MLN, c.volume < 10 * MLN ? 1 : 0)} млн, движение ${c.range}% за сутки`}>
      <Coin symbol={c.symbol} className="sym-coin" />
      {base(c.symbol)}
      <small>{Math.round(c.range)}%</small>
    </span>
  );
}

export function CoinPickCard() {
  // Чей отбор — по плитке «Профиль рынка» выше: второй переключатель был бы дублем.
  const profile = useStore((s) => s.bot?.profile ?? "bluechip");
  const market = useStore((s) => s.config.MARKET_TYPE?.value);
  const lists = useStore((s) => s.symbols);
  const [picks, setPicks] = useState<CoinPicks | null>(null);
  const [draft, setDraft] = useState<Draft | null>(null);
  useEffect(() => {
    api<CoinPicks>("GET", EP.coins).then(setPicks).catch(() => setPicks(null));
  }, []);
  const saved = picks?.[profile];
  useEffect(() => setDraft(saved ? toDraft(saved.pick) : null), [profile, saved]);

  const pick = draft ? readDraft(draft) : null;
  const ok = pick !== null && typeof pick !== "string" ? pick : null;
  const body = ok ? JSON.stringify(ok) : "";
  const [view, setView] = useState<{ at: string; data?: CoinPreview; err?: string } | null>(null);
  const [all, setAll] = useState(false);
  const key = `${profile}${market}${body}${lists.excluded.join()}`;
  useEffect(() => {
    if (!body) return;
    let alive = true;
    const t = setTimeout(() => {
      command("POST", EP.coinsPreview, { profile, pick: JSON.parse(body) })
        .then((r) => alive && setView({ at: key, data: r as unknown as CoinPreview }))
        .catch((e: Error) => alive && setView({ at: key, err: e.message }));
    }, 500);
    return () => {
      alive = false;
      clearTimeout(t);
    };
  }, [key]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!picks || !saved || !draft) return null;
  const fresh = view?.at === key;
  const got = view?.data?.profile === profile ? view.data : undefined;
  const dirty = !ok || !same(ok, saved.pick);
  const none = fresh && got?.fit === 0;
  const set = (k: keyof Draft) => (v: string) => setDraft({ ...draft, [k]: v });
  const save = async (next: CoinPick | null) => {
    const r = await actions.putCoins(profile, next);
    if (r) setPicks(r);
  };
  const field = (k: keyof Draft, label: string, unit: string, hint = "") => (
    <span className="numf">
      <input inputMode="decimal" autoComplete="off" value={draft[k]} placeholder={hint} aria-label={label} onChange={(e) => set(k)(e.target.value)} />
      <span className="u">{unit}</span>
    </span>
  );
  return (
    <article className="card coinpick">
      <div className="card-h">
        <h2>Какие монеты берём</h2>
        <Q tip="Каждая монета ровно в одном профиле. Мем — по категории CoinGecko, блючип — по капитализации, остальное — альткоины. Справочник обновляется раз в сутки, от скачка цены монета в другой профиль не переезжает. Пределы ниже работают внутри профиля. На этих же монетах учится нейросеть и идут проверки." />
        {!same(saved.pick, saved.default) && (
          <button type="button" className="job-gear" aria-label="Вернуть обычный отбор" title="Вернуть обычный отбор" onClick={() => void save(null)}>
            <ArrowCounterClockwise />
          </button>
        )}
      </div>
      <p className="cp-who">
        {WHO[profile]?.(ok?.n ?? saved.pick.n)}
        {got && <b className="num">{got.classes[profile]} на бирже</b>}
      </p>
      <IRow icon={ICO.n} title="Сколько монет" tip={
          profile === "bluechip"
            ? "Сколько крупнейших монет считать блючипами. Альткоины начинаются сразу за ними."
            : "Сколько самых оборотистых монет профиля бот смотрит каждый цикл. Больше монет — больше сигналов, но длиннее цикл и больше запросов к AI."
        }>
        {field("n", "Сколько монет", "шт.")}
      </IRow>
      <IRow icon={ICO.volume} title="Оборот за сутки" tip="Сколько долларов прошло через монету за 24 часа. Маленький оборот — широкий спред и проскальзывание. Пустое поле — без предела.">
        <span className="pair">
          {field("min_volume", "Оборот от, млн $", "млн $", "от")}
          <i aria-hidden="true">–</i>
          {field("max_volume", "Оборот до, млн $", "млн $", "до")}
        </span>
      </IRow>
      <IRow icon={ICO.range} title="Движение за сутки" tip="Насколько цена ходила от низа до верха за 24 часа. «До» убирает разогнанные монеты, «от» — сонные. Пустое поле — без предела.">
        <span className="pair">
          {field("min_range", "Движение от, %", "%", "от")}
          <i aria-hidden="true">–</i>
          {field("max_range", "Движение до, %", "%", "до")}
        </span>
      </IRow>

      <div className={`cp-view${fresh ? "" : " old"}`} aria-live="polite" aria-busy={!fresh}>
        {typeof pick === "string" ? (
          <p className="err">{pick}</p>
        ) : fresh && view?.err ? (
          <p className="note-soon">Список не получен: {view.err}</p>
        ) : !got ? (
          <p className="note-soon">Смотрю рынок…</p>
        ) : (
          <>
            <p className="note-soon">
              {none ? (
                <span className="down">Под эти пределы не подходит ни одна монета.</span>
              ) : (
                <>
                  Сейчас {dirty ? "попали бы" : "подходят"} <b>{got.coins.length}</b> {plural(got.coins.length, ["монета", "монеты", "монет"])}
                  {got.fit > got.coins.length ? ` из ${got.fit}, прошедших пределы` : ok && got.fit < ok.n ? ": больше под пределы не подходит" : ""}
                </>
              )}
            </p>
            <div className="syms">
              {(all ? got.coins : got.coins.slice(0, FEW)).map((c) => (
                <Chip key={c.symbol} c={c} />
              ))}
              {got.coins.length > FEW && (
                <button type="button" className="chip2 more" onClick={() => setAll(!all)}>
                  {all ? "свернуть" : `ещё ${got.coins.length - FEW}`}
                </button>
              )}
            </div>
            {got.out.length > 0 && (
              <>
                <p className="note-soon cp-out">
                  Тоже {OUT_NAME[profile]}, но сегодня пропускаем из-за движения{got.out_n > got.out.length ? ` (всего ${got.out_n})` : ""}. В другой профиль они не переходят.
                </p>
                <div className="syms">
                  {got.out.map((c) => (
                    <Chip key={c.symbol} c={c} out />
                  ))}
                </div>
              </>
            )}
          </>
        )}
      </div>
      {dirty && (
        <div className="btn-row">
          <button className="btn" type="button" onClick={() => setDraft(toDraft(saved.pick))}>
            Отменить
          </button>
          <button className="btn primary" type="button" disabled={!ok || none} onClick={() => ok && void save(ok)}>
            Сохранить
          </button>
        </div>
      )}
      <OwnLists />
    </article>
  );
}
