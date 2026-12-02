// Фоновые задачи бота: бэктест, обучение и тюнинг SAC,
// откат модели, отчёты. Бот продолжает торговать, пока задача идёт.

import { ArrowCounterClockwise, ArrowDown, ArrowsClockwise, ArrowsDownUp, ArrowUp, Brain, CaretRight, ChartBar, ChartLine, CircleDashed, ClockCounterClockwise, Coins, CurrencyBtc, Equals, Fire, GearSix, GitDiff, HourglassMedium, Lightning, ListNumbers, MagnifyingGlass, Percent, Play, Rocket, SealCheck, Sigma, SlidersHorizontal, Sparkle, Target, Timer, TrendDown, Warning, Wrench } from "@phosphor-icons/react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";

import { base, fmtN, pct, plural, share } from "../lib/format";
import { api, command } from "../lib/api";
import { EP } from "../api/endpoints";
import type { JobDone, JobId, JobState, MetaStatus, ModelInfo, ModelsStatus, OpsStatus, ProfileInfo, SacMetrics } from "../lib/types";
import { actions } from "../store/actions";
import { useStore } from "../store";
import { Seg, Toggle } from "../components/controls";
import { IRow, Tiles } from "../components/irow";
import { More } from "../components/more";
import { Q } from "../components/tooltip";
import { HonestyCard } from "./ai";
import { cfg, profileName, stratName } from "./bots";
import { ParamInput } from "./params";
import { AiLogCard, DiagnoseCard } from "./diagnose";
import { ReportsCard } from "./reports";
import { ByHour, ByStrategy, SumCard, useAnalysis } from "./journal";
import { Calendar } from "./terminal/calendar";
import { ExecutionCard, MetricsCard } from "./terminal/metrics";

interface JobDef {
  id: JobId;
  /** Задачи одной группы не идут одновременно (обучение и тюнинг — одна группа). */
  group: string;
  title: string;
  what: string;
  /** Что стоит знать перед запуском — показывается в подтверждении. */
  warn: string;
  button: string;
}

const JOBS: JobDef[] = [
  {
    id: "backtest",
    group: "backtest",
    title: "Бэктест стратегий",
    what: "Прогоняет все стратегии по истории монет профиля, открытого на этой странице, и показывает, как они работали. Таймфрейм и стопы берёт из профиля, рынок — тот, что выбран в «Стратегии». Период и число монет — в шестерёнке справа. Настройки бота не меняет.",
    warn: "Прежние результаты заменятся. Бот продолжит торговать.",
    button: "Запустить бэктест",
  },
  {
    id: "train",
    group: "sac",
    title: "Обучение SAC",
    what: "Учит нейросеть SAC на свежих свечах профиля и проверяет на четырёх отрезках, которых она не видела.",
    warn: "Новая модель заменит текущую и будет ждать вашего допуска; прежнюю можно вернуть кнопкой «Откатить». Процессор будет загружен, бот продолжит торговать.",
    button: "Обучить",
  },
  {
    id: "tune",
    group: "sac",
    title: "Тюнинг и обучение SAC",
    what: "Перебирает 30 вариантов параметров на первой половине истории, затем обучает модель с лучшими. Вторая половина остаётся нетронутой — для честной проверки. Достаточно раз в пару месяцев.",
    warn: "Займёт несколько часов, два этапа: подбор параметров и обучение. Модель заменится новой, прежнюю можно будет вернуть.",
    button: "Подобрать",
  },
  {
    id: "alpha_report",
    group: "alpha_report",
    title: "Преимущество или везение",
    what: "Проверяет на ваших закрытых Paper-сделках, есть ли у стратегий настоящее преимущество (bootstrap Sharpe, Wilcoxon, поправка Bonferroni).",
    warn: "Несколько секунд, ничего не меняет и ничего не тратит.",
    button: "Проверить",
  },
  {
    id: "live_divergence",
    group: "live_divergence",
    title: "Live против бэктеста",
    what: "Сравнивает цену, по которой исполнялись сделки, с моделью проскальзывания из бэктеста.",
    warn: "Несколько секунд, ничего не меняет и ничего не тратит.",
    button: "Сравнить",
  },
  {
    id: "ai_isolation",
    group: "ai_isolation",
    title: "Даёт ли AI преимущество",
    what: "Отделяет вклад AI от голых индикаторов: даёт ли языковая модель что-то сверх них.",
    warn: "Делает около 150 реальных запросов к AI-провайдеру и тратит его дневной лимит. Несколько минут.",
    button: "Проверить AI",
  },
  {
    id: "forecast_report",
    group: "forecast_report",
    title: "Угадывает ли прогнозист",
    what: "Сравнивает выбранный прогноз цены (Chronos или TimesFM) с догадкой «цена не изменится» на монетах профиля, который сейчас торгует. Если прогноз не лучше, его можно выключить: Стратегия → Решение → значок прогноза.",
    warn: "Около 5 минут, процессор будет загружен. Ничего не меняет и ничего не тратит.",
    button: "Проверить прогнозиста",
  },
];

const num = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isFinite(v) ? v : undefined;

/** Одна строка про ход: «34% · осталось ~12 мин · BTC · Свинг». */
function progressText(id: JobId, info: Record<string, unknown>): string {
  const ready = num(info.pct);
  const parts = [ready !== undefined ? `${Math.round(ready)}%` : "запускаю…"];
  const eta = num(info.eta_min);
  if (eta !== undefined) parts.push(`осталось ~${Math.round(eta)} мин`);
  if (id === "backtest" && typeof info.strategy === "string")
    parts.push(
      ...(info.profile ? [profileName(String(info.profile))] : []),
      ...(info.symbol ? [`${base(String(info.symbol))} · ${stratName(info.strategy)}`] : []),
    );
  if (id === "tune" && info.stage === "train")
    parts.push("этап 2 из 2: обучение");
  else if (id === "tune" && num(info.trial) !== undefined)
    parts.push(`попытка ${info.trial}/${info.total ?? "?"}`);
  if (id === "train" && num(info.fold) !== undefined) parts.push(`отрезок ${info.fold} из ${info.folds}`);
  return parts.join(" · ");
}

/** Почему проверка не нашла преимущества — словами. */
const WHY: Record<string, string> = {
  folds: "мало отрезков для проверки",
  fold_share: "обыграла рынок не на большинстве отрезков",
  ci_low_excess: "перевес не отличить от случайности",
  max_drawdown: "слишком глубокая просадка",
};
const whyNot = (m: SacMetrics) => (m.reasons ?? []).map((r) => WHY[r] ?? r).join(", ");

const isWeak = (m: SacMetrics) => Boolean(m.worse) || m.passed === false;

/** Стала ли новая модель лучше прежней: обе проверены на одних и тех же данных. Меньше 0.5 п.п. — не разница. */
function trend(now?: number | null, prev?: number | null): { cls: "up" | "down" | "same"; word: string; icon: JSX.Element } | null {
  if (now == null || prev == null) return null;
  const d = now - prev;
  if (Math.abs(d) < 0.5) return { cls: "same", word: "как прежняя", icon: <Equals weight="bold" /> };
  return d > 0 ? { cls: "up", word: "лучше прежней", icon: <ArrowUp weight="bold" /> } : { cls: "down", word: "хуже прежней", icon: <ArrowDown weight="bold" /> };
}

function Trend({ m, icon = false }: { m: SacMetrics; icon?: boolean }) {
  const t = trend(m.cmp_pct, m.prev_pct);
  if (!t) return null;
  return (
    <span className={`trend ${t.cls}${icon ? " ico" : ""}`} role={icon ? "img" : undefined} aria-label={icon ? t.word : undefined} title={`${icon ? `${t.word}: п` : "П"}режняя модель ${pct(m.prev_pct!)}, новая ${pct(m.cmp_pct!)} — на одних и тех же днях и монетах`}>
      {t.icon}
      {!icon && t.word}
    </span>
  );
}

/** Что с моделью профиля — значком на карточке. */
function modelState(p: ProfileInfo, m?: ModelInfo): { cls: string; text: string; icon: JSX.Element } {
  if (!(m ? m.exists : p.model_exists)) return { cls: "none", text: "не обучена", icon: <CircleDashed weight="bold" /> };
  if (!m) return { cls: "none", text: "обучена", icon: <Brain weight="bold" /> };
  if (APPROVED.has(m.stage)) return { cls: "ok", text: "допущена", icon: <SealCheck weight="fill" /> };
  if (isWeak(m.metrics)) return { cls: "bad", text: "без преимущества", icon: <TrendDown weight="bold" /> };
  return { cls: "wait", text: "ждёт допуска", icon: <HourglassMedium weight="fill" /> };
}

function resultText(id: JobId, d: JobDone): string {
  if (!d.ok) return `Не получилось: ${d.error ?? "ошибка бота"}.`;
  if (id === "backtest" && d.significant != null) {
    const where = [profileName(d.profile ?? ""), d.market === "spot" ? "спот" : "фьючерсы", `${d.coins} ${plural(d.coins ?? 0, ["монета", "монеты", "монет"])}`, `${d.months} мес`].join(", ");
    if (!d.enough) return `${where}: ни у одной стратегии не набралось 100 сделок, судить рано: возьмите период длиннее или больше монет.`;
    const best = d.best ? ` Лучшая по Sharpe — ${stratName(d.best.strategy)} (${d.best.sharpe}, сделок ${d.best.trades}).` : "";
    return d.significant
      ? `${where}: преимущество на истории показали ${d.significant} из ${d.n}, с поправкой на перебор.${best} Проверьте их на другом периоде, прежде чем верить.`
      : `${where}: устойчивого преимущества нет ни у одной из ${d.n} стратегий.${best}`;
  }
  if (id === "backtest")
    return `Готово: ${d.n} стратегий${d.best ? `. Лучший Sharpe — ${stratName(d.best.strategy)} (${d.best.sharpe}, сделок ${d.best.trades})` : ""}. Sharpe ниже нуля значит, что стратегия не заработала на истории.`;
  if (id === "train" || id === "tune") return d.passed ? `Модель обучена: преимущество есть на ${d.folds_won} из ${d.folds?.length} отрезков.` : `Модель обучена, но преимущества нет: ${whyNot(d) || "проверка не пройдена"}.`;
  if (id === "forecast_report" && d.output) return d.output.split("\n")[0];
  return "Готово.";
}

const BT_MONTHS = [3, 6, 12];
const BT_COINS = [3, 5, 10];
const BT_SEC_PER_CANDLE = 0.009;

const BT_KEY = "bitbot.backtest";

/** Период и число монет бэктеста: помнит этот браузер, настройки бота не трогает. Профиль — тот, что открыт на странице. */
function useBacktest() {
  const { chosen, spot } = useLearnProfile();
  const [pick, setPick] = useState(() => {
    try {
      const v = JSON.parse(localStorage.getItem(BT_KEY) ?? "{}") as { months?: number; coins?: number };
      return { months: BT_MONTHS.includes(v.months ?? 0) ? v.months! : 3, coins: BT_COINS.includes(v.coins ?? 0) ? v.coins! : 5 };
    } catch {
      return { months: 3, coins: 5 };
    }
  });
  const set = (v: Partial<typeof pick>) => {
    const next = { ...pick, ...v };
    setPick(next);
    try {
      localStorage.setItem(BT_KEY, JSON.stringify(next));
    } catch {
      /* без хранилища выбор живёт до закрытия страницы */
    }
  };
  const candles = (pick.coins * pick.months * 43_200) / (parseInt(chosen?.timeframe ?? "15", 10) || 15);
  const min = Math.max(5, Math.round((candles * BT_SEC_PER_CANDLE) / 60 / 5) * 5); // замер на ноутбуке
  const time = min < 60 ? `${min} мин` : `${(min / 60).toFixed(1).replace(".", ",")} ч`;
  return { ...pick, set, profile: chosen, time, text: `«${chosen?.label ?? "Блючипы"}», ${spot ? "спот" : "фьючерсы"}, ${pick.months} мес., ${pick.coins} ${plural(pick.coins, ["монета", "монеты", "монет"])}` };
}

/** Проверка: круглый значок и есть кнопка. Наведение показывает «пуск», во время работы вокруг бежит кольцо. */
function JobRow({ def }: { def: JobDef }) {
  const job: JobState | undefined = useStore((s) => s.jobs[def.id]);
  const groupSource = useStore((s) => s.jobGroups[def.group]);
  const online = useStore((s) => s.alive);
  const [confirm, setConfirm] = useState(false);
  // Группа занята, а своего прогресса нет — запустили из другого окна или по расписанию.
  const foreign = groupSource !== undefined && !job?.running;
  const d = job?.done;
  const run = Boolean(job?.running);
  const done = num(job?.info.pct) ?? 0;
  const off = !online ? "Нет связи с ботом" : foreign ? "Уже идёт" : undefined;
  const bt = useBacktest();
  const isBt = def.id === "backtest";
  const [gear, setGear] = useState(false);
  return (
    <li className={`job${run ? " run" : d ? (d.ok ? " ok" : " bad") : ""}${confirm ? " ask" : ""}`}>
      <button type="button" className="job-go" aria-label={run ? `${def.title}: выполняется` : `${def.button}: ${def.title}`} aria-expanded={confirm} disabled={run || Boolean(off)} title={run ? undefined : (off ?? def.button)} onClick={() => setConfirm(!confirm)}>
        {run && (
          <svg className={`job-ring${done ? "" : " wait"}`} viewBox="0 0 48 48" aria-hidden="true">
            <circle className="bg" cx="24" cy="24" r="22.5" />
            <circle cx="24" cy="24" r="22.5" pathLength={100} strokeDasharray={`${done || 28} 100`} />
          </svg>
        )}
        <span className="g-ico">{STEP_ICON[def.id]}</span>
        <span className="g-play">
          <Play weight="fill" />
        </span>
      </button>
      <div className="job-h">
        <b>{def.title}</b>
        <Q tip={def.what} />
        {isBt && (
          <button type="button" className="job-gear" aria-label="Период и монеты бэктеста" title="Период и монеты" aria-expanded={gear} onClick={() => setGear(!gear)}>
            <GearSix />
          </button>
        )}
      </div>
      {isBt && (
        <div className="fold" data-open={gear}>
          <div>
            <div className="bt-set">
              <div className="bt-row">
                <span>Период</span>
                <Seg label="Период" value={bt.months} options={BT_MONTHS.map((m) => [m, `${m} мес.`] as const)} onChange={(months) => bt.set({ months })} />
              </div>
              <div className="bt-row">
                <span>Монеты</span>
                <Seg label="Монеты" value={bt.coins} options={BT_COINS.map((n) => [n, String(n)] as const)} onChange={(coins) => bt.set({ coins })} />
              </div>
            </div>
          </div>
        </div>
      )}
      {run ? (
        <p className="note-soon" role="progressbar" aria-valuenow={Math.round(done)} aria-valuemin={0} aria-valuemax={100} aria-label={def.title}>
          {progressText(def.id, job!.info)}. Приложение можно закрыть.
        </p>
      ) : foreign ? (
        <p className="note-soon">Идёт, запущено {groupSource === "telegram" ? "из Telegram" : "в другом окне"}.</p>
      ) : d ? (
        <div className={`job-res ${d.ok ? "" : "down"}`}>
          <p className="note-soon">{resultText(def.id, d)}</p>
          {d.ok && d.output && (
            <details className="sig-more">
              <summary>Отчёт</summary>
              <pre className="job-out">{d.output}</pre>
            </details>
          )}
        </div>
      ) : (
        <p className="note-soon">Ещё не запускали</p>
      )}
      {confirm && !run && (
        <div className="confirm-box">
          <span>{isBt ? `${bt.text}: примерно ${bt.time}, в первый раз дольше — качаются свечи. ${def.warn}` : def.warn}</span>
          <div className="btn-row">
            <button className="btn" type="button" onClick={() => setConfirm(false)}>
              Отмена
            </button>
            <button
              className="btn primary"
              type="button"
              onClick={() => {
                setConfirm(false);
                void (isBt ? actions.runJob(def.id, bt.profile?.id, { months: bt.months, coins: bt.coins }) : actions.runJob(def.id));
              }}
            >
              Запустить
            </button>
          </div>
        </div>
      )}
    </li>
  );
}

const ALPHA_JOBS: JobId[] = [
  "backtest",
  "alpha_report",
  "live_divergence",
  "ai_isolation",
  "forecast_report",
];

/** Нейросеть SAC участвует в решениях только в режимах «Нейросеть» и «AI + нейросеть». */
function sacRole(mode: string, votes: boolean): { used: boolean; text: string } {
  if (mode === "dqn")
    return {
      used: true,
      text: "Сейчас сделки решает именно эта нейросеть — качество обучения напрямую влияет на торговлю.",
    };
  if (mode === "hybrid")
    return votes
      ? { used: true, text: "Нейросеть доказала, что точнее AI: сделка открывается, только когда они согласны." }
      : { used: false, text: "Решает AI. Нейросеть отвечает на те же вопросы и ни на что не влияет, пока не докажет, что точнее." };
  return {
    used: false,
    text: "Режим сейчас без SAC — обучение пока ни на что не влияет. Включается выбором режима «Нейросеть» или «AI + нейросеть».",
  };
}

const when = (iso: string | null): string =>
  iso
    ? new Date(iso).toLocaleDateString("ru-RU", {
        day: "numeric",
        month: "long",
      })
    : "";

/** Выбор профиля: у каждого своя модель, таймфрейм и число монет, обучаем ту, что выбрана. */
/** Значки задач и шагов пути: одинаковые в строке задачи и в «Пути к реальным деньгам». */
const STEP_ICON: Record<string, JSX.Element> = {
  model: <Brain />,
  train: <Brain />,
  tune: <Brain />,
  backtest: <ClockCounterClockwise />,
  alpha_report: <Sigma />,
  live_divergence: <GitDiff />,
  ai_isolation: <Sparkle />,
  forecast_report: <ChartLine />,
};

const PROFILE_ICON: Record<string, JSX.Element> = { bluechip: <CurrencyBtc />, altcoin: <Rocket />, meme: <Fire /> };

function ProfilePicker({
  profiles,
  models,
  value,
  onChange,
}: {
  profiles: ProfileInfo[];
  models: ModelInfo[];
  value: string;
  onChange: (id: string) => void;
}) {
  const wrap = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<{
    x: number;
    y: number;
    w: number;
    h: number;
  } | null>(null);
  // Рамка выбранной карточки плавно переезжает на новую; следим и за шириной окна.
  const measure = () => {
    const el = wrap.current?.querySelector<HTMLElement>(
      '[aria-checked="true"]',
    );
    setBox(
      el
        ? {
            x: el.offsetLeft,
            y: el.offsetTop,
            w: el.offsetWidth,
            h: el.offsetHeight,
          }
        : null,
    );
  };
  useLayoutEffect(measure, [value, profiles.length]);
  useEffect(() => {
    if (!wrap.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(wrap.current);
    return () => ro.disconnect();
  }, []);
  return (
    <div
      className="prof-pick"
      role="radiogroup"
      aria-label="Профиль для обучения"
      ref={wrap}
    >
      <i
        className="prof-ind"
        aria-hidden="true"
        style={
          box
            ? {
                transform: `translate(${box.x}px, ${box.y}px)`,
                width: box.w,
                height: box.h,
              }
            : { display: "none" }
        }
      />
      {profiles.map((p) => {
        const m = models.find((x) => x.profile === p.id);
        const st = modelState(p, m);
        return (
          <button key={p.id} type="button" role="radio" aria-checked={p.id === value} className={`prof ${p.id === value ? "on" : ""}`} onClick={() => onChange(p.id)}>
            <span className={`prof-st ${st.cls}`} role="img" aria-label={`Модель ${st.text}`} title={`Модель ${st.text}`}>
              {st.icon}
            </span>
            <span className="prof-ico" aria-hidden="true">
              {PROFILE_ICON[p.id] ?? <ChartBar />}
            </span>
            <b>{p.label}</b>
            <span>
              {p.timeframe} · {p.train_top_n} монет
            </span>
            {p.model_exists && <span className="prof-m">модель от {when(p.trained_at)}</span>}
            <span className="prof-f">
              {m && <Trend m={m.metrics} icon />}
              {p.active && <i className="pill ok">торгует сейчас</i>}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/** Профиль, который сейчас смотрят в «Обучении» (по умолчанию — торгующий), и рынок его модели. */
function useLearnProfile() {
  const profiles = useStore((s) => s.profiles);
  const picked = useStore((s) => s.learnProfile);
  const spot = useStore((s) => cfg<string>(s.config, "MARKET_TYPE", "linear") === "spot");
  const chosen = profiles.find((p) => p.id === picked) ?? profiles.find((p) => p.active) ?? profiles[0];
  return { profiles, chosen, spot, pick: (id: string) => useStore.setState({ learnProfile: id }) };
}

export function ModelCard() {
  const { profiles, chosen, spot, pick } = useLearnProfile();
  const mode = useStore((s) => s.bot?.mode ?? "ai");
  const status = useStore((s) => s.models);
  const duel = useStore((s) => s.opsStatus?.duel ?? null);
  const role = sacRole(mode, Boolean(duel?.votes));
  return (
    <article className="card learn-model">
      <div className="card-h">
        <h2>
          <Brain className="h-ico" />
          Нейросеть SAC
        </h2>
        <span className={`pill sp ${role.used ? "ok" : ""}`}>{role.used ? "участвует в решениях" : mode === "hybrid" ? "наблюдает" : "сейчас не используется"}</span>
      </div>
      <p className="note-soon role">{role.text}</p>
      <ul className="jobs">
        {chosen && (
          <li className="job">
            <div className="job-h">
              <b>Модели для рынка</b>
              <span className="mkt-now">
                {spot ? <Coins weight="duotone" /> : <ArrowsDownUp weight="bold" />}
                <b>{spot ? "Спот" : "Фьючерсы"}</b>
                {spot ? "только покупка" : "лонг и шорт"}
              </span>
              <Q tip="У каждого профиля монет две модели: для спота (купить и продать) и для фьючерсов (лонг и шорт). Показаны модели выбранного рынка; рынок переключается во вкладке «Стратегия»." />
            </div>
            <ProfilePicker profiles={profiles} models={status?.models ?? []} value={chosen.id} onChange={pick} />
            {!chosen.active && <p className="note-soon">Этот профиль сейчас не торгует: модель начнёт работать, когда вы переключитесь на него.</p>}
          </li>
        )}
        {chosen && <SacActions profile={chosen} spot={spot} />}
        {chosen && <ApprovalRow profile={chosen} used={role.used} status={status} reload={loadModels} />}
        {chosen?.active && chosen.model_exists && <DuelRow duel={duel} />}
        {chosen && <SacSettings profile={chosen} trades={status?.models.find((x) => x.profile === chosen.id)?.trades ?? 0} />}
      </ul>
    </article>
  );
}

/** Сколько займёт обучение на обычном ноутбуке: 50 000 шагов ≈ 20 минут (четыре отрезка по три сети); первая загрузка двух лет истории — ещё минут 15. */
const minutes = (steps: number) => {
  const m = Math.round(((steps / 50_000) * 20) / 5) * 5;
  return m < 60 ? `≈${Math.max(5, m)} мин` : `≈${(m / 60).toFixed(m % 60 ? 1 : 0).replace(".", ",")} ч`;
};

type SacAsk = "train" | "tune" | "rollback";

/** Обучить, подобрать параметры, откатить: три кнопки-значка; во время работы на их месте — живой значок процесса. */
function SacActions({ profile, spot }: { profile: ProfileInfo; spot: boolean }) {
  const jobs = useStore((s) => s.jobs);
  const busy = useStore((s) => "sac" in s.jobGroups);
  const online = useStore((s) => s.alive);
  const profiles = useStore((s) => s.profiles);
  const steps = useStore((s) => cfg<number>(s.config, "TOTAL_TIMESTEPS", 50_000));
  const [ask, setAsk] = useState<SacAsk | null>(null);
  const [roll, setRoll] = useState<"" | "run" | "done">("");
  useEffect(() => {
    setAsk(null);
    setRoll("");
  }, [profile.id]);
  const runId = jobs.tune?.running ? "tune" : jobs.train?.running ? "train" : null;
  const info = runId ? jobs[runId]!.info : {};
  const who = profiles.find((p) => p.id === info.profile)?.label;
  const last = [jobs.train?.done, jobs.tune?.done]
    .filter((d): d is JobDone => Boolean(d && d.profile === profile.id && (d.market === "spot") === spot))
    .sort((a, b) => (b.at ?? 0) - (a.at ?? 0))[0];
  const rollback = async () => {
    setAsk(null);
    setRoll("run");
    const from = Date.now();
    const ok = await actions.rollbackModel(profile.id);
    // Откат мгновенный: даём анимации один оборот, чтобы было видно, что произошло.
    await new Promise((r) => setTimeout(r, Math.max(0, 900 - (Date.now() - from))));
    setRoll(ok ? "done" : "");
    if (ok) {
      loadModels();
      setTimeout(() => setRoll(""), 4000);
    }
  };
  const pctNow = num(info.pct) ?? 0;
  if (runId || roll)
    return (
      <li className="job">
        <div className={`sac-live ${roll ? `roll ${roll}` : runId}`} role="status">
          <SacPulse pct={roll ? null : pctNow > 0 ? pctNow : null} icon={roll === "done" ? <SealCheck weight="fill" /> : roll ? <ArrowCounterClockwise weight="bold" /> : runId === "tune" ? <SlidersHorizontal weight="duotone" /> : <Brain weight="duotone" />} />
          <div className="sac-live-t">
            <b>{roll === "done" ? "Вернулась прежняя модель" : roll ? "Возвращаю прежнюю модель…" : runId === "tune" ? "Подбираю параметры" : "Обучаю нейросеть"}</b>
            <span>
              {roll === "done"
                ? "Передумали — нажмите «Откатить» ещё раз"
                : roll
                  ? profile.label
                  : `${who ?? profile.label}${pctNow > 0 ? ` · ${progressText(runId!, info)}` : " · скачиваю историю монет"}`}
            </span>
            {!roll && <small>Приложение можно закрыть: бот доработает сам</small>}
          </div>
        </div>
      </li>
    );
  const acts: { id: SacAsk; icon: JSX.Element; name: string; sub: string; off?: string }[] = [
    { id: "train", icon: <Brain weight="duotone" />, name: profile.model_exists ? "Переобучить" : "Обучить", sub: minutes(steps) },
    { id: "tune", icon: <SlidersHorizontal weight="duotone" />, name: "Подобрать", sub: "параметры, ≈40 мин" },
    { id: "rollback", icon: <ArrowCounterClockwise weight="bold" />, name: "Откатить", sub: profile.can_rollback ? "к прежней" : "прежней нет", off: profile.can_rollback ? undefined : "Прежняя версия появится после переобучения" },
  ];
  return (
    <li className="job">
      <div className="sac-acts" role="group" aria-label={`Модель профиля ${profile.label}`}>
        {acts.map((a) => {
          const off = !online ? "Нет связи с ботом" : busy ? "Идёт другое обучение" : a.off;
          return (
            <button key={a.id} type="button" className={`sac-act ${a.id}`} aria-pressed={ask === a.id} disabled={Boolean(off)} title={off ?? JOBS.find((j) => j.id === a.id)?.what} onClick={() => setAsk(ask === a.id ? null : a.id)}>
              <span className="sac-ico" aria-hidden="true">
                {a.icon}
              </span>
              <b>{a.name}</b>
              <small>{a.sub}</small>
            </button>
          );
        })}
      </div>
      {ask && (
        <div className="confirm-box">
          <span>
            «{profile.label}», {spot ? "спот" : "фьючерсы"}.{" "}
            {ask === "rollback" ? "Модель поменяется местами с той, что была до последнего обучения. Повторный откат вернёт всё обратно." : JOBS.find((j) => j.id === ask)!.warn}
          </span>
          <div className="btn-row">
            <button className="btn" type="button" onClick={() => setAsk(null)}>
              Отмена
            </button>
            <button
              className="btn primary"
              type="button"
              onClick={() => {
                if (ask === "rollback") return void rollback();
                setAsk(null);
                void actions.runJob(ask, profile.id);
              }}
            >
              {ask === "rollback" ? "Откатить" : "Запустить"}
            </button>
          </div>
        </div>
      )}
      {/* Удачный итог виден ниже, в «Допуске»; здесь — только почему не получилось. */}
      {last && !last.ok && !ask && (
        <p className="note-soon sac-last down">
          {when(last.at ? new Date(last.at * 1000).toISOString() : null)}: {resultText("train", last)}
        </p>
      )}
    </li>
  );
}

/** Живой значок процесса: кольцо прогресса, «дышащая» иконка и бегущие искры. pct=null — время неизвестно. */
function SacPulse({ pct, icon }: { pct: number | null; icon: JSX.Element }) {
  const c = 2 * Math.PI * 34;
  return (
    <span className={`sac-pulse${pct === null ? " wait" : ""}`} role="img" aria-label={pct === null ? "Выполняется" : `Выполнено ${Math.round(pct)}%`}>
      <svg viewBox="0 0 76 76" aria-hidden="true">
        <circle className="bg" cx="38" cy="38" r="34" />
        <circle className="fg" cx="38" cy="38" r="34" strokeDasharray={c} strokeDashoffset={pct === null ? c * 0.72 : c * (1 - Math.min(100, pct) / 100)} />
      </svg>
      <i className="spark" />
      <i className="spark" />
      <i className="spark" />
      <span className="sac-ico">{icon}</span>
    </span>
  );
}

function AlphaCard() {
  return (
    <article className="card learn-alpha">
      <div className="card-h">
        <h2>
          <MagnifyingGlass className="h-ico" />
          Есть ли преимущество
        </h2>
        <Q tip="Преимущество — заработок сверх случайности. Проверки показывают, есть ли у стратегий и AI настоящее преимущество или пока везение." />
      </div>
      <ul className="jobs">
        {ALPHA_JOBS.map((id) => (
          <JobRow key={id} def={JOBS.find((j) => j.id === id)!} />
        ))}
      </ul>
    </article>
  );
}

/** Путь к реальным деньгам. Модель у каждого профиля своя, поэтому первый шаг зависит от профиля; четыре проверки
 *  общие: они про стратегии, AI и все сделки бота. «Готово» у проверки — выполнена, а не «преимущество найдено». */
const PATH: { id: JobId; label: string }[] = [
  { id: "backtest", label: "Бэктест" },
  { id: "alpha_report", label: "Преимущество или везение" },
  { id: "live_divergence", label: "Live против бэктеста" },
  { id: "ai_isolation", label: "Вклад AI" },
];

function usePath() {
  useModels();
  const jobs = useStore((s) => s.jobs);
  const models = useStore((s) => s.models);
  const { chosen } = useLearnProfile();
  const busy = jobs.train?.running ? jobs.train : jobs.tune?.running ? jobs.tune : null;
  const mine = Boolean(busy && chosen && (busy.info.profile ?? chosen.id) === chosen.id);
  const st = chosen ? modelState(chosen, models?.models.find((m) => m.profile === chosen.id)) : null;
  // Пройден, только когда модель допущена: обученная, но слабая дела не продвигает.
  const model = { id: "model", label: "Нейросеть", tip: mine ? "Модель учится" : `Модель ${st?.text ?? "не обучена"}`, st: mine ? "run" : st?.cls === "ok" ? "ok" : st?.cls === "bad" ? "bad" : st?.cls === "wait" ? "warn" : "" };
  const rest = PATH.map((p) => {
    const j = jobs[p.id];
    return { ...p, tip: undefined, st: j?.running ? "run" : j?.done ? (j.done.ok ? "ok" : "bad") : "" };
  });
  const steps = [model, ...rest];
  return { steps, done: steps.filter((s) => s.st === "ok").length };
}

/** «Главная» в режиме «Простой»: путь к реальным деньгам одной полосой, подробности — в «Профи». */
export function PathBar() {
  const { steps, done } = usePath();
  const next = steps.find((s) => s.st !== "ok");
  const open = () => {
    useStore.getState().setUi("pro");
    useStore.getState().setTab("learn");
  };
  return (
    <button className="card path-bar" type="button" title="Открыть шаги в «Обучении»" onClick={open}>
      <span className="pb-t">
        <b>Путь к реальным деньгам</b>
        <small>{next ? `Дальше: ${next.label}` : "Все проверки пройдены"}</small>
      </span>
      <span className="pb-s" role="img" aria-label={`Пройдено ${done} из ${steps.length}`}>
        {steps.map((x) => (
          <i key={x.id} className={x.st} />
        ))}
      </span>
      <span className="pb-n num" aria-hidden="true">
        {done}/{steps.length}
      </span>
      <CaretRight weight="bold" aria-hidden="true" />
    </button>
  );
}

function LearnPath() {
  const { steps, done } = usePath();
  const { profiles, chosen, spot, pick } = useLearnProfile();
  const models = useStore((s) => s.models);
  return (
    <article className="card learn-hero">
      <div className="learn-hero-t">
        <h2>Путь к реальным деньгам</h2>
        <div className="path-who">
          <span className="path-prof" role="radiogroup" aria-label="Для какого профиля показан путь">
            {profiles.map((p) => {
              const m = modelState(p, models?.models.find((x) => x.profile === p.id));
              return (
                <button key={p.id} type="button" role="radio" aria-checked={p.id === chosen?.id} title={`${p.label}: модель ${m.text}`} className={m.cls} onClick={() => pick(p.id)}>
                  {PROFILE_ICON[p.id] ?? <ChartBar />}
                  <i className={`dot ${m.cls === "wait" ? "warn" : m.cls}`} />
                </button>
              );
            })}
          </span>
          <p>
            {chosen ? `«${chosen.label}», ${spot ? "спот" : "фьючерсы"}` : "Профиль не выбран"}. Модель у каждого профиля своя, четыре проверки общие.
          </p>
        </div>
        <ol className="path-steps">
          {steps.map((s) => (
            <li key={s.id} className={s.st} title={s.tip}>
              <span className="ps-ico" aria-hidden="true">
                {STEP_ICON[s.id]}
              </span>
              <span>{s.label}</span>
            </li>
          ))}
        </ol>
      </div>
      <div className="learn-meter" style={{ "--p": Math.round((done / steps.length) * 100) } as React.CSSProperties} role="img" aria-label={`Выполнено ${done} из ${steps.length}`}>
        <b className="num">
          {done}
          <small>/{steps.length}</small>
        </b>
        <span>выполнено</span>
      </div>
    </article>
  );
}

const APPROVED = new Set(["paper", "canary", "production"]);

/** Модели профилей на выбранном рынке — спрашиваем у бота. */
const loadModels = () =>
  void command("POST", EP.modelStatus)
    .then((r) => useStore.setState({ models: r as unknown as ModelsStatus }))
    .catch(() => useStore.setState({ models: null }));

/** Перечитывать после обучения, тюнинга и смены рынка. */
function useModels() {
  const online = useStore((s) => s.alive);
  const trained = useStore((s) => s.jobs.train?.done?.at);
  const tuned = useStore((s) => s.jobs.tune?.done?.at);
  const market = useStore((s) => cfg<string>(s.config, "MARKET_TYPE", "linear"));
  useEffect(() => {
    if (!online) return;
    loadModels();
    void useStore.getState().loadJobs().catch(() => undefined); // файлы моделей у рынков разные
  }, [online, trained, tuned, market]);
}

/** Допуск модели к торговле: без него нейросеть не голосует, даже если обучена. */
const day = (ms: number) => new Date(ms).toLocaleDateString("ru-RU", { day: "numeric", month: "short" });

/** Итог проверки: отрезки истории по порядку и вердикт. */
function SacCheck({ m }: { m: SacMetrics }) {
  if (!m.folds?.length) return <p className="note-soon">Результата проверки нет: модель обучена вне приложения.</p>;
  return (
    <div className="sac-check">
      <div className={`sac-verdict ${m.passed ? "ok" : "bad"}`}>
        {m.passed ? <SealCheck weight="fill" /> : <Warning weight="fill" />}
        <span>
          <b>{m.passed ? "Преимущество есть" : "Преимущества нет"}</b>
          <small>{m.passed ? `обыграла рынок на ${m.folds_won} из ${m.folds.length} отрезков` : whyNot(m)}</small>
        </span>
        <Q tip="История делится на отрезки. На каждом три сети учатся заново на прошлом, решает их среднее; модель и торгует дни, которых не видела: с комиссией, проскальзыванием, funding и стопом. Сравнивается с «купить и держать» или «не торговать» — что лучше. Прошлое не гарантирует будущего." />
      </div>
      <ol className="sac-folds">
        {m.folds.map((f) => (
          <li key={f.from} className={f.win ? "win" : ""} title={f.win ? "Обыграла рынок" : "Рынок был лучше"}>
            <small>
              {day(f.from)} – {day(f.to)}
            </small>
            <b className={f.sac_pct >= 0 ? "up" : "down"}>{pct(f.sac_pct, 1)}</b>
            <small>рынок {pct(f.bh_pct, 1)}</small>
          </li>
        ))}
      </ol>
      <p className="note-soon">
        Типичная монета за всё время: {pct(m.sac_pct ?? 0, 1)}, рынок {pct(m.bh_pct ?? 0, 1)}.
        {m.unseen_pct != null && ` На монетах, которых не видела: ${pct(m.unseen_pct, 1)}.`}
        {m.in_market != null && ` В сделке ${share(m.in_market)} времени.`}
      </p>
    </div>
  );
}

function ApprovalRow({ profile, used, status, reload }: { profile: ProfileInfo; used: boolean; status: ModelsStatus | null; reload: () => void }) {
  const [confirm, setConfirm] = useState(false);
  const busy = useStore((s) => "sac" in s.jobGroups);
  const m: ModelInfo | undefined = status?.models.find((x) => x.profile === profile.id);
  const head = (
    <div className="job-h">
      <b>Допуск к торговле</b>
      <Q tip="Обученная модель торгует только после вашего допуска. Сначала посмотрите проверку на днях, которых она не видела. Сама открывает сделки, уменьшает и закрывает их; стоп-лосс остаётся страховкой. Новое обучение снимает допуск. Допуск действует только в Paper: в Live нейросеть пока не голосует." />
    </div>
  );
  if (!status || !m) return <li className="job">{head}<p className="note-soon">Нет связи с ботом — статус модели появится, когда он ответит.</p></li>;
  if (!m.exists) return <li className="job">{head}<p className="note-soon">Модели этого профиля ещё нет — обучите её кнопкой выше.</p></li>;
  const ok = APPROVED.has(m.stage);
  return (
    <li className="job">
      {head}
      <p className="note-soon">
        <span className={`pill sp ${ok ? "ok" : ""}`}>{ok ? "допущена к Paper" : "ждёт вашего решения"}</span> <Trend m={m.metrics} />
      </p>
      <SacCheck m={m.metrics} />
      {ok ? (
        <p className="note-soon">
          {used ? "Нейросеть голосует в сделках этого профиля." : "Допущена, но сейчас сделки решает не она."}
          {!status.paper && " Сейчас включён Live, а там она не голосует: нужна полная проверка от 14 дней в Paper, и в приложении её пока нет."}
        </p>
      ) : confirm ? (
        <div className="confirm-box">
          <span>
            В режиме «Нейросеть» сделки профиля «{profile.label}» будет решать она, а в «AI + нейросеть» получит голос, когда окажется точнее AI. Деньги
            виртуальные (paper); снять допуск — откатом или новым обучением.
          </span>
          <div className="btn-row">
            <button className="btn" type="button" onClick={() => setConfirm(false)}>
              Отмена
            </button>
            <button
              className="btn primary"
              type="button"
              onClick={() => {
                setConfirm(false);
                void actions.approveModel(profile.id).then(reload);
              }}
            >
              Допустить
            </button>
          </div>
        </div>
      ) : (
        <button className="btn" type="button" disabled={busy} title={busy ? "Идёт обучение" : undefined} onClick={() => setConfirm(true)}>
          Допустить к Paper
        </button>
      )}
    </li>
  );
}

/** Кто точнее: один и тот же вопрос AI и нейросети (куда цена пойдёт первой), ответы сверяются со свечами. */
function DuelRow({ duel }: { duel: OpsStatus["duel"] }) {
  const n = duel?.n ?? 0;
  const need = duel?.need ?? 200;
  const state = duel?.votes ? "спорит с AI" : duel?.proven ? "точнее, ждёт допуска" : n >= need ? "пока не точнее" : "копит счёт";
  return (
    <li className="job">
      <div className="job-h">
        <b>Нейросеть против AI</b>
        <Q tip="Нейросеть и AI отвечают на один вопрос: куда цена пойдёт сначала, вверх или вниз. Через 16 свечей ответы сверяются с рынком. Голос в режиме «AI + нейросеть» она получит, когда на 200 общих вопросах окажется точнее AI и это не похоже на случайность. После нового обучения счёт начинается заново." />
        <span className={`pill sp ${duel?.votes ? "ok" : ""}`}>{state}</span>
      </div>
      {n > 0 && duel?.sac != null && duel.ai != null ? (
        <ul className="duel" aria-label="Доля верных ответов">
          {(
            [
              ["Нейросеть", duel.sac, <Brain key="s" />],
              ["AI", duel.ai, <Sparkle key="a" />],
            ] as const
          ).map(([name, v, icon]) => (
            <li key={name} className={v === Math.max(duel.sac!, duel.ai!) && duel.sac !== duel.ai ? "top" : ""}>
              {icon}
              <span>{name}</span>
              <i aria-hidden="true">
                <em style={{ width: share(v) }} />
              </i>
              <b>{share(v)}</b>
            </li>
          ))}
        </ul>
      ) : (
        <p className="note-soon">Счёт начнётся с первыми ответами AI: нужен ключ и режим с AI.</p>
      )}
      <div className="prog" role="progressbar" aria-valuenow={Math.min(n, need)} aria-valuemin={0} aria-valuemax={need} aria-label="Общих проверок">
        <i style={{ width: `${Math.min(100, (n / need) * 100)}%` }} />
      </div>
      <p className="note-soon">
        {n} из {need} проверок
      </p>
    </li>
  );
}

const STEPS = [
  [50_000, "Быстро", <Lightning key="f" />],
  [150_000, "Дольше", <Timer key="m" />],
  [500_000, "Тщательно", <Brain key="l" />],
] as const;
const EVERY = [25, 50, 100];

/** Настройки обучения: общие для всех моделей; монеты и таймфрейм у каждой свои — их задаёт профиль. */
function SacSettings({ profile, trades }: { profile: ProfileInfo; trades: number }) {
  const [open, setOpen] = useState(false);
  const config = useStore((s) => s.config);
  const schema = useStore((s) => s.schema);
  const steps = cfg<number>(config, "TOTAL_TIMESTEPS", 50_000);
  const mode = cfg<string>(config, "ONLINE_LEARNING_MODE", "disabled");
  const every = Math.max(1, cfg<number>(config, "ONLINE_LEARNING_TRIGGER", 50));
  const on = mode === "periodic";
  const have = trades % every;
  const def = (k: string) => schema.find((d) => d.key === k);
  const preset = STEPS.find(([v]) => v === steps);
  const minC = def("TRAIN_MIN_CANDLES");
  const topN = def("TRAIN_TOP_N");
  const trig = def("ONLINE_LEARNING_TRIGGER");
  return (
    <li className="job sac-set">
      <More
        icon={<GearSix />}
        title="Настройки обучения"
        sub={`${preset ? preset[1].toLowerCase() : `${fmtN(steps, 0)} шагов`}, ${minutes(steps)} · ${on ? `само каждые ${every} сделок` : "само не переобучается"}`}
        open={open}
        onToggle={() => setOpen(!open)}
      >
        <div className="sac-set-b">
          <p className="note-soon">Общие для всех моделей. Монеты и таймфрейм у каждой свои: их задаёт профиль.</p>
          <div className="sac-f">
            <b>
              Сколько учить <Q tip="Чем дольше, тем больше ситуаций увидит модель. Дольше не значит лучше: слишком долгая учёба заставляет её запоминать прошлое. Время — для обычного ноутбука." />
            </b>
            <Tiles value={preset ? String(steps) : null} label="Сколько учить" options={STEPS.map(([v, n, icon]) => [String(v), n, icon, minutes(v)] as const)} onChange={(v) => void actions.patchConfig({ TOTAL_TIMESTEPS: Number(v) })} />
            {!preset && <small>Сейчас своё значение: {fmtN(steps, 0)} шагов</small>}
          </div>
          <IRow
            icon={<ArrowsClockwise />}
            title="Переобучать автоматически"
            tip="Новую модель бот проверяет на тех же данных, что и прежнюю. Прошла проверку и лучше прежней — заменяет её и ждёт вашего допуска. Не стала — остаётся прежняя. Счёт сделок свой у каждой модели."
            sub={
              !on
                ? "Выключено: модель меняется только кнопками выше"
                : `«${profile.label}»: ${have} из ${every} сделок до следующего обучения`
            }
          >
            <Toggle on={on} label="Переобучать автоматически" onChange={(v) => void actions.patchConfig({ ONLINE_LEARNING_MODE: v ? "periodic" : "disabled" })} />
          </IRow>
          {on && (
            <>
              <div className="prog" role="progressbar" aria-valuenow={have} aria-valuemin={0} aria-valuemax={every} aria-label="Сделок до переобучения">
                <i style={{ width: `${(have / every) * 100}%` }} />
              </div>
              <div className="sac-every" role="group" aria-label="Через сколько сделок переобучать">
                <span>Через</span>
                {EVERY.map((n) => (
                  <button key={n} type="button" className="btn" aria-pressed={every === n} onClick={() => void actions.patchConfig({ ONLINE_LEARNING_TRIGGER: n })}>
                    {n}
                  </button>
                ))}
                {trig && <ParamInput d={trig} label="Своё число сделок" />}
              </div>
            </>
          )}
          {topN && on && (
            <IRow icon={<ListNumbers />} title="Монет при автообучении" tip={topN.hint || undefined}>
              <ParamInput d={topN} label="Монет при автообучении" />
            </IRow>
          )}
          {minC && (
            <IRow icon={<ClockCounterClockwise />} title="Минимум истории у монеты" tip="Монеты с более короткой историей в обучение не берутся: по ним модель выучит случайность." sub="в свечах таймфрейма профиля">
              <ParamInput d={minC} label="Минимум свечей на монету" />
            </IRow>
          )}
        </div>
      </More>
    </li>
  );
}

/** Настоящая вероятность: что обещал сигнал и что вышло; мета-модель учится на этих же сделках. */
export function MetaCard() {
  const [m, setM] = useState<MetaStatus | null>(null);
  const on = useStore((s) => cfg<boolean>(s.config, "META_GATE", false));
  useEffect(() => {
    api<MetaStatus>("GET", EP.metaStatus).then(setM).catch(() => setM(null));
  }, []);
  const left = m ? Math.max(0, m.need - m.have) : 0;
  return (
    <article className="card learn-meta">
      <div className="card-h">
        <h2>
          <Percent className="h-ico" />
          Настоящая вероятность
        </h2>
        <Q tip="«Уверенность» — это оценка сигнала самим ботом, а не шанс на прибыль. Здесь видно, сколько сделок с такой уверенностью на самом деле вышли в плюс. Мета-модель учится на этих сделках и считает честный шанс для каждой новой." />
      </div>
      {!m ? (
        <p className="note-soon">Журнал решений недоступен.</p>
      ) : (
        <>
          {m.bins && m.bins.length > 0 ? (
            <ul className="truth" aria-label="Обещал сигнал и вышло на деле">
              {m.bins.map((b) => (
                <li key={b.promised}>
                  <span className="truth-l">
                    обещал <b>{share(b.promised)}</b>
                  </span>
                  <span className="truth-bar" aria-hidden="true">
                    <i className="p" style={{ width: share(b.promised) }} />
                    <i className={`w ${m.break_even != null && b.won >= m.break_even ? "up" : "down"}`} style={{ width: share(b.won) }} />
                    {m.break_even != null && <em style={{ left: share(m.break_even) }} />}
                  </span>
                  <span className="truth-r">
                    вышло <b>{share(b.won)}</b>
                    <small>
                      {b.n} {plural(b.n, ["сделка", "сделки", "сделок"])}
                    </small>
                  </span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="note-soon">Появится после первых закрытых сделок.</p>
          )}
          {m.break_even != null && <p className="note-soon">Черта — {share(m.break_even)}: столько сделок должно быть в плюсе, чтобы выйти в ноль.</p>}
          <IRow
            icon={<Target />}
            title="Пускать в сделку по настоящей вероятности"
            tip="Бот откроет сделку, только если похожие решения окупались. Включить можно, когда мета-модель пройдёт проверку на сделках, которых не видела. Если позже она её не пройдёт, бот снова работает без неё."
            off={!m.ready && !on}
            sub={m.ready ? (on ? "решает вместе с остальными проверками" : "модель готова, включаете вы") : left ? `нужно ещё ${left} ${plural(left, ["сделка", "сделки", "сделок"])}, затем проверка` : "сделок хватает, но проверку модель пока не прошла"}
          >
            <Toggle on={on} disabled={!m.ready && !on} label="Пускать в сделку по настоящей вероятности" onChange={(v) => void actions.patchConfig({ META_GATE: v })} />
          </IRow>
          <div className="prog" role="progressbar" aria-valuenow={Math.min(m.have, m.need)} aria-valuemin={0} aria-valuemax={m.need} aria-label="Сделок для мета-модели">
            <i style={{ width: `${Math.min(100, (m.have / m.need) * 100)}%` }} />
          </div>
          <p className="note-soon">
            {m.have} из {m.need} сделок{m.unmatched > 0 && `; ещё ${m.unmatched} без записи решения в учёбу не идут`}
          </p>
        </>
      )}
    </article>
  );
}

/** «Обучение» — движок бота: путь к реальным деньгам, SAC, мета-модель, проверки преимущества. */
export function Learn() {
  return (
    <section className="view enter learn" aria-label="Обучение">
      <LearnPath />
      <div className="cols">
        <div className="col">
          <ModelCard />
        </div>
        <div className="col">
          <AlphaCard />
          <MetaCard />
        </div>
      </div>
    </section>
  );
}

/** «Аналитика» — что вышло: метрики, что с ботом, ответы AI и разбор сделок. */
/** Сверху — сколько заработали и почему, ниже — где именно, потом AI; служебное свёрнуто внизу. */
export function Stats() {
  const a = useAnalysis();
  const [tech, setTech] = useState(false);
  return (
    <section className="view enter learn" aria-label="Аналитика">
      <SumCard a={a} />
      <MetricsCard />
      <div className="cols">
        <div className="col">
          <DiagnoseCard />
        </div>
        <div className="col">
          <Calendar />
        </div>
      </div>
      {a.all && a.all.length > 0 && (
        <div className="cols">
          <div className="col">
            <ByStrategy trades={a.all} pick={a.setStrategy} picked={a.strategy} />
          </div>
          <div className="col">
            <ByHour trades={a.trades} />
          </div>
        </div>
      )}
      <div className="cols">
        <div className="col">
          <HonestyCard />
        </div>
        <div className="col">
          <AiLogCard />
        </div>
      </div>
      <More icon={<Wrench weight="bold" />} title="Служебное" sub="качество исполнения, проверка базы, разбор решения" open={tech} onToggle={() => setTech(!tech)}>
        <div className="cols">
          <div className="col">
            <ExecutionCard />
          </div>
          <div className="col">
            <ReportsCard />
          </div>
        </div>
      </More>
    </section>
  );
}
