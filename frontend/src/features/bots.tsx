// Карточки вкладки «Бот»: что торговать, стратегии, режим риска, тонкая настройка, открытие сделок.
// По узлам конвейера их раскладывает features/pipeline.tsx.

import { useEffect, useRef, useState, type ReactNode } from "react";

import { fmtN, opsSummary, plural, readinessReason, share } from "../lib/format";
import type { ConfigValues, RiskPreset, SettingDef, Strategy } from "../lib/types";
import { actions } from "../store/actions";
import { useStore } from "../store";
import { ArrowsClockwise, Binoculars, Broadcast, Broom, CheckSquare, Database, Funnel, HandCoins, ListChecks, Notebook, ShieldCheck, Square, SlidersHorizontal, CheckCircle, Crosshair, CurrencyBtc, Fire, HandTap, Lightning, LinkSimple, Rocket, SkipForward, Target, Waves } from "@phosphor-icons/react";

import { Seg, Toggle } from "../components/controls";
import { IRow, Tiles } from "../components/irow";
import { More } from "../components/more";
import { ModeMark, ModePick } from "../components/mode";
import { strategyIcon } from "./strategyIcon";
import { Icon } from "../components/icon";
import { Q, hideTip, showTip } from "../components/tooltip";
import { STRATEGY_INFO } from "./strategyInfo";
import { ParamInput, ParamList } from "./params";
import { templateOf, templateValues } from "./rules";

export const STRATEGY_NAME: Record<string, string> = {
  context_signal: "Сигнал контекста",
  scalping: "Скальпинг",
  sentiment: "Настроение соцсетей",
  amd: "AMD: накопление → выброс",
  fibonacci_retracement: "Откат по Фибоначчи",
  liquidity_sweep: "Снятие ликвидности",
  fair_value_gap: "Fair Value Gap",
  bollinger_bands: "Полосы Боллинджера",
  swing_trading: "Свинг",
  cvd_divergence: "Дивергенция CVD",
  trend_following: "По тренду",
  support_resistance: "Поддержка и сопротивление",
  // Профильные варианты слиты в одну стратегию; имена остаются в истории сделок.
  volume_spike_meme: "Всплеск объёма",
  momentum_burst: "Импульс",
  inverse_fair_value_gap: "Обратный FVG",
  rsi_momentum: "RSI-моментум",
  ema_crossover: "Пересечение EMA",
  breakout: "Пробой",
  mean_reversion: "Возврат к среднему",
  volume_spike_altcoin: "Всплеск объёма",
  volume_spike_bluechip: "Всплеск объёма",
  volume_spike: "Всплеск объёма",
  macd_crossover: "Пересечение MACD",
  pump_exit: "Выход из пампа",
  supertrend: "SuperTrend",
  dual_thrust: "Dual Thrust",
  ttm_squeeze: "TTM Squeeze",
  adx_trend_birth: "Рождение тренда (ADX)",
  vwap_reversion: "Возврат к VWAP",
  crash_bounce: "Отскок после обвала",
  bear_hedge: "Медвежий шорт",
  ichimoku: "Ишимоку",
  parabolic_sar: "Parabolic SAR",
  vortex: "Vortex",
  stoch_rsi: "StochRSI",
  williams_r: "Williams %R",
  keltner_fade: "Кельтнер: возврат",
  obv_trend: "OBV-тренд",
  mfi_trend: "MFI-тренд",
  chaikin_osc: "Осциллятор Чайкина",
  coppock: "Кривая Коппока",
  coral_trend: "Coral Trend",
  kst: "KST",
  rvi: "RVI",
  waddah_attar: "Waddah Attar",
  zlsma: "ZLSMA",
  cci_aroon: "CCI + Aroon",
  engulfing_trend: "Поглощение по тренду",
  chaikin_money_flow: "Chaikin Money Flow",
  fisher_transform: "Fisher Transform",
  kdj: "KDJ",
  klinger: "Klinger",
  awesome_saucer: "Awesome Oscillator",
  heikin_ashi: "Heikin Ashi",
  rsi_divergence: "Дивергенция RSI",
  shooting_star: "Падающая звезда",
  cci_reversion: "CCI: возврат",
  ifr2: "IFR2",
  stochastic: "Стохастик",
  adx_dmi: "ADX/DMI",
  chandelier: "Chandelier Exit",
  halftrend: "HalfTrend",
  ssl_channel: "SSL Channel",
  ad_line_trend: "Линия A/D",
  ease_of_movement: "Ease of Movement",
  elder_force: "Индекс силы Элдера",
  vwap_trend: "VWAP-тренд",
  vw_macd: "MACD по VWMA",
  poc_reversion: "Возврат к POC",
  bollinger_reentry: "Возврат в Боллинджер",
  dual_momentum: "Двойной моментум",
  gtaa_ma: "Тайминг по SMA",
  spike_reversal: "Разворот после всплеска",
};
/** Сделки по доверенным Telegram-каналам записаны как «tg:канал». */
export const stratName = (k: string): string => (k.startsWith("tg:") ? `Канал @${k.slice(3)}` : (STRATEGY_NAME[k] ?? k));

export const cfg = <T,>(c: ConfigValues, key: string, fallback: T): T => (c[key]?.value as T) ?? fallback;

/** Плечо одной строкой, как его выбирает бот: на споте 1×, «Фикс» — своё, иначе — до максимума. */
export const levText = (c: ConfigValues, spot: boolean): string =>
  spot ? "1×" : cfg<string>(c, "LEVERAGE_MODE", "volatility") === "fixed" ? `${cfg(c, "LEVERAGE", 3)}×` : `до ${cfg(c, "LEVERAGE_MAX", 5)}×`;

type LevMode = RiskPreset["LEVERAGE_MODE"];
const ico = (d: string) => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={d} />
  </svg>
);
/** Подписи пресетов. Сами значения — из бота (GET /api/risk/presets), одни на приложение и бота. */
/** Пресет риска ставит и пороги защит: один выбор вместо двух. */
const PRESET_TPL = { conservative: "strict", moderate: "base", aggressive: "loose" } as const;

export const PRESET_META: Record<string, { name: string; d: string; icon: JSX.Element }> = {
  conservative: {
    name: "Консервативный",
    d: "Редкие сделки, маленький риск, строгая защита",
    icon: ico("M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"),
  },
  moderate: {
    name: "Умеренный",
    d: "Баланс между частотой сделок и риском",
    icon: ico("M12 3v18M7 21h10M3 7h18M6 7l-3 7a3 3 0 0 0 6 0zM18 7l-3 7a3 3 0 0 0 6 0z"),
  },
  aggressive: {
    name: "Агрессивный",
    d: "Больше сделок и риска, без защиты от просадки",
    icon: ico(
      "M4.5 16.5c-1.5 1.26-2 5-2 5s3.74-.5 5-2c.71-.84.7-2.13-.09-2.91a2.18 2.18 0 0 0-2.91-.09zM12 15l-3-3a22 22 0 0 1 2-3.95A12.88 12.88 0 0 1 22 2c0 2.72-.78 7.5-6 11a22.35 22.35 0 0 1-4 2zM9 12H4s.55-3.03 2-4c1.62-1.08 5 0 5 0M12 15v5s3.03-.55 4-2c1.08-1.62 0-5 0-5",
    ),
  },
};

const PROFILES = [
  ["bluechip", "Блючипы"],
  ["altcoin", "Альткоины"],
  ["meme", "Мемкоины"],
] as const;
export const profileName = (p: string): string => PROFILES.find(([v]) => v === p)?.[1] ?? p;

// ── Как рискуем: пресеты + ручная настройка ───────────────────────────────────

/** Ключ пресета риска, совпадающего с настройками; undefined — свои настройки. Пороги защиты пресет
 * тоже ставит, поэтому сверяем и их: иначе после правки порога вернуть пресет нажатием было нельзя. */
export function presetOf(c: ConfigValues, presets: Record<string, RiskPreset>, schema: SettingDef[]): string | undefined {
  const now: RiskPreset = {
    MAX_POSITIONS: cfg(c, "MAX_POSITIONS", 3),
    RISK_PER_TRADE: cfg(c, "RISK_PER_TRADE", 0.02),
    DRAWDOWN_SCALE_ENABLED: cfg(c, "DRAWDOWN_SCALE_ENABLED", true),
    LEVERAGE_MODE: cfg<LevMode>(c, "LEVERAGE_MODE", "volatility"),
  };
  return Object.entries(presets).find(
    ([k, p]) =>
      (!(k in PRESET_TPL) || templateOf(c, schema) === PRESET_TPL[k as keyof typeof PRESET_TPL]) &&
      p.MAX_POSITIONS === now.MAX_POSITIONS &&
      Math.abs(p.RISK_PER_TRADE - now.RISK_PER_TRADE) < 1e-9 &&
      p.DRAWDOWN_SCALE_ENABLED === now.DRAWDOWN_SCALE_ENABLED &&
      p.LEVERAGE_MODE === now.LEVERAGE_MODE,
  )?.[0];
}

/** Выбрать пресет риска: его значения и набор порогов защиты (одно место — карточка «Как рискуем» и схема). */
export const applyPreset = (k: string, presets: Record<string, RiskPreset>, schema: SettingDef[]) => {
  const p = presets[k];
  if (p) void actions.patchConfig({ ...p, ...(k in PRESET_TPL ? templateValues(PRESET_TPL[k as keyof typeof PRESET_TPL], schema) : {}) });
};

export const presetName = (k: string | undefined): string => (k ? (PRESET_META[k]?.name ?? k) : "свои настройки");

/** Значение слайдера меняется сразу, а на сервер уходит через полсекунды после последнего движения. */
function useDebouncedPatch<T>(server: T, key: string, toServer: (v: T) => unknown = (v) => v): [T, (v: T) => void] {
  const [local, setLocal] = useState(server);
  const timer = useRef<ReturnType<typeof setTimeout>>();
  useEffect(() => setLocal(server), [server]);
  useEffect(() => () => clearTimeout(timer.current), []);
  const set = (v: T) => {
    setLocal(v);
    clearTimeout(timer.current);
    timer.current = setTimeout(() => void actions.patchConfig({ [key]: toServer(v) }), 500);
  };
  return [local, set];
}

/**
 * Единственное место, где меняются сделки одновременно, размер сделки и плечо.
 * «Уменьшать при просадке» — в «Правилах защиты» (пресет ставит и его).
 */
/** simple — режим «Простой»: только пресеты, без ручной настройки. */
/** Тонкие настройки плеча по режиму (как в _calc_dynamic_leverage): «Фикс» тоже ограничен минимумом и максимумом. */
const LEV: Record<string, string[]> = {
  fixed: ["LEVERAGE", "LEVERAGE_MIN", "LEVERAGE_MAX"],
  volatility: ["LEVERAGE_MIN", "LEVERAGE_MAX", "LEVERAGE_TARGET_RISK"],
  full: ["LEVERAGE_MIN", "LEVERAGE_MAX", "LEVERAGE_TARGET_RISK", "LEVERAGE_DD_THRESHOLD"],
};
const LIVE_SHARES = [5, 25, 50, 100];
const FILTERS = ["CORRELATION_WINDOW", "MAX_SPREAD_PCT", "MAX_POSITION_SIZE"];
const KILL = ["LIVE_ALPHA_KILL_ENABLED", "LIVE_ALPHA_KILL_MIN_TRADES", "LIVE_ALPHA_KILL_EV_THRESHOLD"];

const OPS_ICON: Record<string, ReactNode> = {
  DATA_QUALITY_GATE: <Funnel />,
  DB_BACKUP_ENABLED: <Database />,
  WS_SHADOW_ENABLED: <Broadcast />,
  RISK_GATE_SHADOW: <Binoculars />,
  AI_SANITIZE_PROMPT: <Broom />,
  AI_STRICT_VALIDATION: <ListChecks />,
  AI_RAG_CONTEXT: <Notebook />,
  FUNDING_IN_PNL: <HandCoins />,
};

const OPS_GROUPS = [
  ["act", "Сделки и учёт"],
  ["ai", "Проверка AI"],
  ["watch", "Только наблюдают"],
] as const;

/** Что защищает бота и смотрит за ним: каждую функцию можно включить и выключить. */
export function OpsCard() {
  const ops = useStore((s) => s.opsStatus);
  const config = useStore((s) => s.config);
  const resume = cfg<boolean>(config, "AUTO_RESUME", false);
  const aiReady = useStore((s) => Boolean(s.ai?.providers.some((p) => p.usable)));
  const paper = useStore((s) => s.bot?.paper ?? true);
  // Нажатие видно сразу (значение настройки), подробности бот пришлёт следом.
  const v = ops && opsSummary({ ...ops, flags: Object.fromEntries(Object.entries(ops.flags).map(([k, on]) => [k, k in config ? cfg<boolean>(config, k, on) : on])) }, aiReady);
  return (
    <article className="card">
      <div className="card-h">
        <h2>
          <ShieldCheck className="h-ico" />
          Защита и наблюдение
        </h2>
        <Q tip="Что проверяет сделки и смотрит за ботом. Включается и выключается сразу, без перезапуска." />
        <ModeMark paper={paper} />
      </div>
      <IRow
        icon={<ArrowsClockwise />}
        title="Продолжать после сбоя"
        tip="Бот упал и поднялся сам. Включено — торгует дальше. Выключено — ждёт кнопки «Запустить». Упал больше трёх раз за час — ждёт в любом случае. После включения компьютера или сервера бот ждёт кнопки всегда."
        tone={resume ? "ok" : undefined}
        off={!resume}
      >
        <Toggle on={resume} label="Продолжать после сбоя" onChange={(on) => void actions.patchConfig({ AUTO_RESUME: on })} />
      </IRow>
      {!v ? (
        <p className="note-soon">Бот ещё не прислал статус — появится после первого цикла.</p>
      ) : (
        <>
          {v.emergency > 0 && (
            <div className="honest">
              {Icon.warn}
              <div>
                <b>Аварийный режим, уровень {v.emergency}.</b> Новые сделки ограничены.
              </div>
            </div>
          )}
          {OPS_GROUPS.map(([role, name]) => {
            const lines = v.lines.filter((l) => l.role === role);
            if (!lines.length) return null;
            return (
              <div className="ops-g" key={role} role="group" aria-label={name}>
                <h3>{name}</h3>
                {lines.map((l) => (
                  <IRow key={l.key} icon={OPS_ICON[l.key]} title={l.label} tip={l.hint} sub={l.sub || undefined} off={l.state === "off"} tone={l.alarm ? "bad" : l.state === "ok" ? "ok" : undefined}>
                    <Toggle on={l.state !== "off"} label={l.label} onChange={(v) => void actions.patchConfig({ [l.key]: v })} />
                  </IRow>
                ))}
              </div>
            );
          })}
        </>
      )}
    </article>
  );
}

const signed = (v: number) => `${v < 0 ? "−" : "+"}$${fmtN(Math.abs(v), 0)}`;

/** Порог уверенности и похожесть монет: у Paper и Live свои числа, переключатель показывает нужные. */
function EntryFilters({ paperNow }: { paperNow: boolean }) {
  const [paper, setPaper] = useState(paperNow);
  useEffect(() => setPaper(paperNow), [paperNow]);
  const c = useStore((s) => s.config);
  const schema = useStore((s) => s.schema);
  const def = (key: string) => schema.find((d) => d.key === (paper ? `${key}_PAPER` : key));
  const conf = def("MIN_SIGNAL_CONFIDENCE");
  const corr = def("MAX_CORRELATION");
  const corrNow = corr ? cfg<number>(c, corr.key, Number(corr.default)) : 0;
  const who = paper ? "Paper" : "Live";
  return (
    <div className="field" id="risk-conf">
      <div className="field-h">
        <span>
          Фильтры входа <Q tip="Бот пропускает сделку, если сигнал недостаточно уверен, монета слишком похожа на уже открытые, спред широкий или позиция слишком крупная. У Paper и Live свои пороги." />
        </span>
        <ModePick paper={paper} now={paperNow} onChange={setPaper} label="Чьи пороги показать" />
      </div>
      <div className="entry-f" key={who}>
        {conf && (
          <IRow
            icon={Icon.gate}
            title="Уверенность в сигнале"
            tip="Насколько бот должен быть уверен в сделке, чтобы войти. Выше — сделок меньше, но они надёжнее по оценке самого бота. Меняется сразу."
            sub={`входить, если не ниже ${share(cfg<number>(c, conf.key, Number(conf.default)))}`}
          >
            <ParamInput d={conf} label={`Мин. уверенность сигнала, ${who}`} />
          </IRow>
        )}
        {corr && (
          <IRow
            icon={<LinkSimple />}
            title="Похожесть на открытые"
            tip="Монеты, которые ходят вместе, — это одна и та же ставка. Бот не откроет новую, если её движение похоже на уже открытую сильнее порога."
            off={!corrNow}
            sub={corrNow ? `пропускать, если похожа больше чем на ${share(corrNow)}` : "фильтр выключен"}
          >
            {corrNow > 0 && <ParamInput d={corr} label={`Макс. похожесть, ${who}`} />}
            <Toggle on={corrNow > 0} label={`Фильтр похожих монет, ${who}`} onChange={(on) => void actions.patchConfig({ [corr.key]: on ? Number(corr.default) : 0 })} />
          </IRow>
        )}
      </div>
      <ParamList keys={FILTERS} />
    </div>
  );
}

export function RiskCard({ simple = false }: { simple?: boolean }) {
  const c = useStore((s) => s.config);
  const schema = useStore((s) => s.schema);
  const presets = useStore((s) => s.riskPresets);
  const balance = useStore((s) => s.balance);
  const paper = useStore((s) => s.bot?.paper ?? true);
  const active = presetOf(c, presets, schema);
  // Пока не трогали, раскрыто только у «Своих настроек»; дальше решает нажатие.
  const [open, setOpen] = useState<boolean | null>(null);
  const manual = open ?? (active === undefined && Object.keys(presets).length > 0);
  const spot = cfg<string>(c, "MARKET_TYPE", "linear") === "spot";
  const lev = cfg<LevMode>(c, "LEVERAGE_MODE", "volatility");
  const lever = levText(c, spot);
  const jump = useStore((s) => s.riskManual);
  useEffect(() => {
    if (!jump) return;
    setOpen(true);
    useStore.setState({ riskManual: false });
    // Место известно, только когда плашка раскрылась. Нужная строка подсвечивается: рядом есть похожие.
    setTimeout(() => {
      const box = document.getElementById("risk-conf");
      box?.scrollIntoView({ behavior: "smooth", block: "start" });
      const row = box?.querySelector(".irow");
      row?.classList.add("here");
      setTimeout(() => row?.classList.remove("here"), 2400);
    }, 380);
  }, [jump]);
  const kill = cfg<boolean>(c, "LIVE_ALPHA_KILL_ENABLED", true);
  const [risk, setRisk] = useDebouncedPatch(+(cfg(c, "RISK_PER_TRADE", 0.02) * 100).toFixed(2), "RISK_PER_TRADE", (v) => +(v / 100).toFixed(4));
  const [slots, setSlots] = useDebouncedPatch(cfg(c, "MAX_POSITIONS", 3), "MAX_POSITIONS");
  const one = (balance * risk) / 100;
  const liveShare = Math.round(cfg(c, "LIVE_CAPITAL_SHARE", 1) * 100);
  const stress = useStore((s) => s.opsStatus?.stress ?? null);
  return (
    <article className="card">
      <div className="card-h">
        <h2>Как рискуем</h2>
        <span className="pill sp">{active ? presetName(active) : simple ? "Свои настройки (Профи)" : "Свои настройки"}</span>
      </div>
      <div className="presets">
        {Object.entries(PRESET_META).map(([k, m]) => {
          const p = presets[k];
          return (
            <button key={k} className="preset" type="button" aria-pressed={k === active} disabled={!p} onClick={() => p && k !== active && applyPreset(k, presets, schema)}>
              <span className="pi">{m.icon}</span>
              <b>{m.name}</b>
              <span className="pd">{m.d}</span>
              {p && (
                <dl>
                  <div>
                    <dt>Сделок сразу</dt>
                    <dd>{p.MAX_POSITIONS}</dd>
                  </div>
                  <div>
                    <dt>Размер сделки</dt>
                    <dd>{+(p.RISK_PER_TRADE * 100).toFixed(2)}%</dd>
                  </div>
                  <div>
                    <dt>Защита просадки</dt>
                    <dd>{p.DRAWDOWN_SCALE_ENABLED ? "вкл" : "выкл"}</dd>
                  </div>
                </dl>
              )}
              {Icon.check}
            </button>
          );
        })}
      </div>
      <p className="preview">
        При балансе <b>${fmtN(balance, 0)}</b> бот вложит в одну сделку до <b>${fmtN(one, 0)}</b>. Открыто может быть до <b>{slots}</b>{" "}
        {plural(slots, ["сделки", "сделок", "сделок"])} сразу, всего до <b>${fmtN(one * slots, 0)}</b>.{" "}
        <Q tip={`Это вложенная сумма, а не убыток. Убыток зависит от стопа: сделка на $${fmtN(one, 0)} со стопом в 5% потеряет около $${fmtN(one * 0.05, one < 200 ? 1 : 0)} плюс комиссию.`} />
      </p>
      {stress && stress.n > 0 && (
        <IRow
          icon={<Waves />}
          title="Если BTC резко сдвинется на 20%"
          tip="Оценка по открытым сейчас сделкам: в обвал монеты ходят вместе, поэтому каждая считается не спокойнее BTC. Стоп-лоссы не учтены — на резком движении цена их проскакивает. Предел задаётся ниже, в «Правилах защиты»."
          sub={stress.loss_pct > 0 ? `хуже всего ${stress.down < stress.up ? "падение" : "рост"}: счёт потеряет ${share(stress.loss_pct)}` : "открытые сделки уравновешены"}
          tone={stress.loss_pct >= 0.1 ? "warn" : undefined}
        >
          <span className="stress-v num">
            <i className={stress.down < 0 ? "down" : "up"}>↓ {signed(stress.down)}</i>
            <i className={stress.up < 0 ? "down" : "up"}>↑ {signed(stress.up)}</i>
          </span>
        </IRow>
      )}
      {!simple && (
        <More icon={<SlidersHorizontal />} title="Ручная настройка" sub="размер сделки, плечо, фильтры входа, отключение убыточных стратегий" open={manual} onToggle={() => setOpen(!manual)}>
        <div className="manual">
          <div className="field">
            <div className="field-h">
              <span>
                Размер сделки <Q tip="Какую долю баланса бот вкладывает в одну сделку. Это потолок: при просадке или слабой статистике сделка бывает меньше. Меняется сразу, для новых сделок." />
              </span>
              <output className="num">
                {risk}% · ${fmtN(one, 0)}
              </output>
            </div>
            <input type="range" min="0.5" max="5" step="0.5" value={risk} aria-label="Размер сделки, % баланса" onChange={(e) => setRisk(+e.target.value)} />
            <div className="quick">
              {[1, 2, 4].map((v) => (
                <button key={v} className="btn" type="button" aria-pressed={risk === v} onClick={() => setRisk(v)}>
                  {v}%
                </button>
              ))}
            </div>
          </div>
          <div className="field">
            <div className="field-h">
              <span>
                Доля счёта в Live{" "}
                <Q tip="Сколько реального счёта отдать боту: размер сделок считается от этой доли, остальное он не трогает. Начните с 5%, прибавляйте, когда увидите результат. Если сделка выйдет меньше минимума Bybit (около $5), она не откроется. В Paper не действует, меняется сразу." />
              </span>
              {paper && <output className="num dim">сейчас Paper</output>}
            </div>
            <Seg className="full" label="Доля счёта в Live" value={liveShare} options={LIVE_SHARES.map((v) => [v, `${v}%`] as const)} onChange={(v) => void actions.patchConfig({ LIVE_CAPITAL_SHARE: v / 100 })} />
          </div>
          <div className="field">
            <div className="field-h">
              <span>
                Сделок одновременно{" "}
                <Q tip="Когда все места заняты, бот перестаёт искать новые сделки и только следит за открытыми. Так он экономит AI-запросы. В Paper можно поставить 15: статистика копится быстрее." />
              </span>
              <span className="stepper">
                <button className="btn" type="button" aria-label="Меньше" disabled={slots <= 1} onClick={() => setSlots(slots - 1)}>
                  −
                </button>
                <output>{slots}</output>
                <button className="btn" type="button" aria-label="Больше" disabled={slots >= 20} onClick={() => setSlots(slots + 1)}>
                  +
                </button>
              </span>
            </div>
          </div>
          <div className="field">
            <div className="field-h">
              <span>
                Плечо <Q tip="Фикс — всегда одно плечо. По волатильности — меньше плеча на резких монетах. Макс — максимальное плечо из настроек." />
              </span>
              <output className="num">{lever}</output>
            </div>
            <Seg
              className="full"
              value={lev}
              disabled={spot}
              options={[
                ["fixed", "Фикс"],
                ["volatility", "По волатильности"],
                ["full", "Макс"],
              ]}
              onChange={(v) => void actions.patchConfig({ LEVERAGE_MODE: v })}
            />
            {spot ? <p>На споте плеча и шортов нет.</p> : <ParamList keys={LEV[lev] ?? LEV.volatility} />}
          </div>
          <EntryFilters paperNow={paper} />
          <div className="field">
            <div className="field-h">
              <span>
                Kill-switch стратегий <Q tip="Стратегия выключается сама, если её средний результат в реальных сделках хуже порога." />
              </span>
              <output className="num">{kill ? "вкл" : "выкл"}</output>
            </div>
            <ParamList keys={KILL} />
          </div>
          <p className="note-soon">
            Поменяли вручную — вверху «Свои настройки». Пресет можно выбрать снова в любой момент. Всё меняется сразу, без перезапуска; размер и плечо — для новых сделок. Уменьшение сделок
            при просадке — в «Правилах защиты».
          </p>
        </div>
        </More>
      )}
    </article>
  );
}

// ── Подтверждение сделок ──────────────────────────────────────────────────────

const DECISION_MIN = 10;
const DECISION_MAX = 120; // дольше ждать нельзя: цена уходит, сигнал устаревает
const DECISION_QUICK = [
  [15, "15 с"],
  [30, "30 с"],
  [60, "1 мин"],
  [120, "2 мин"],
] as const;

export function ConfirmCard() {
  const c = useStore((s) => s.config);
  const paper = useStore((s) => s.bot?.paper ?? true);
  const say = useStore((s) => s.say);
  const auto = cfg(c, "AUTO_EXECUTE", false);
  const timeout = cfg<number>(c, "TELEGRAM_CONFIRM_TIMEOUT", 60);
  const onTimeout = cfg<string>(c, "CONFIRM_ON_TIMEOUT", "execute");
  const setTimeoutSec = (raw: string) => {
    const v = Math.round(Number(raw));
    if (!Number.isFinite(v)) return;
    const clamped = Math.max(DECISION_MIN, Math.min(DECISION_MAX, v));
    if (clamped !== v) say(`Время на решение — от ${DECISION_MIN} до ${DECISION_MAX} секунд.`);
    if (clamped !== timeout) void actions.patchConfig({ TELEGRAM_CONFIRM_TIMEOUT: clamped });
  };
  // Время и «если не ответил» — только при подтверждении; в Paper свёрнуты: там не спрашивают.
  const timing = (
    <>
          <div className="field">
            <div className="field-h">
              <span>
                Время на решение
              </span>
              <output className="num">{timeout} с</output>
            </div>
            <div className="quick">
              {DECISION_QUICK.map(([v, label]) => (
                <button key={v} className="btn" type="button" aria-pressed={timeout === v} onClick={() => void actions.patchConfig({ TELEGRAM_CONFIRM_TIMEOUT: v })}>
                  {label}
                </button>
              ))}
              <span className="numf" style={{ flex: "none", width: 104 }}>
                <input
                  key={timeout}
                  type="number"
                  min={DECISION_MIN}
                  max={DECISION_MAX}
                  step="1"
                  inputMode="numeric"
                  defaultValue={timeout}
                  aria-label="Своё время на решение, секунд"
                  onBlur={(e) => setTimeoutSec(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
                />
                <span className="u">с</span>
              </span>
            </div>

          </div>
          <div className="field">
            <div className="field-h">
              <span>Если не ответил</span>
            </div>
            <Tiles
              value={onTimeout}
              options={[
                ["execute", "Открыть сделку", <CheckCircle />],
                ["skip", "Пропустить", <SkipForward />],
              ]}
              label="Если не ответил вовремя"
              onChange={(v) => void actions.patchConfig({ CONFIRM_ON_TIMEOUT: v })}
            />
          </div>
    </>
  );
  return (
    <article className="card">
      <div className="card-h">
        <h2>Открытие сделок</h2>
      </div>
      <div className="field">
        <div className="field-h">
          <span>
            Как открывать <Q tip="Автоматически — бот нашёл сигнал и сразу открыл сделку. С подтверждением — каждая сделка приходит вам в Telegram и сюда." />
          </span>
        </div>
        <Tiles
          value={auto ? "auto" : "confirm"}
          options={[
            ["auto", "Автоматически", <Lightning />, "сразу по сигналу"],
            ["confirm", "С подтверждением", <HandTap />, "спросит в Telegram"],
          ]}
          label="Как открывать сделки"
          onChange={(v) => void actions.patchConfig({ AUTO_EXECUTE: v === "auto" })}
        />
        <p>
          {auto
            ? "Нашёл сигнал — сразу открывает сделку, без ожидания: в торговле важна скорость."
            : "Бот присылает каждую сделку в Telegram и в приложение и ждёт вашего решения."}
        </p>
        {paper && <p className="note-soon">В Paper бот не спрашивает: подтверждение работает только в Live.</p>}
      </div>
      {!auto && !paper && timing}
      {!auto && paper && (
        <details className="sig-more">
          <summary>Время на решение и «если не ответил» (для Live)</summary>
          {timing}
        </details>
      )}
    </article>
  );
}

// ── Что торговать ─────────────────────────────────────────────────────────────

/** Профиль монет и авто-сезон; рынок (спот/фьючерсы) — над схемой, рядом с «кто решает». */
export function WhatCard() {
  const c = useStore((s) => s.config);
  const profile = useStore((s) => s.bot?.profile ?? null);
  const seasonAuto = cfg<string>(c, "SEASON_SWITCH_MODE", "alert") === "auto";
  return (
    <article className="card">
      <div className="card-h">
        <h2>Что торговать</h2>
      </div>
      <div className="field">
        <div className="field-h">
          <span>
            Профиль рынка <Q tip="Меняется сразу. Вместе с монетами профиль ставит свои размер сделки, стоп, свечи и паузу между проверками. Свои числа задайте после выбора профиля." />
          </span>
          {seasonAuto && <span className="pill">авто по сезону</span>}
        </div>
        <Tiles
          value={profile}
          options={[
            ["bluechip", "Блючипы", <CurrencyBtc />, "крупнейшие монеты"],
            ["altcoin", "Альткоины", <Rocket />, "все остальные"],
            ["meme", "Мемкоины", <Fire />, "только мемы"],
          ]}
          onChange={(v) => void actions.setProfile(v)}
          label="Профиль рынка"
        />
      </div>
      <IRow icon={<ArrowsClockwise />} title="Менять профиль по сезону" tip="Бот следит за сезоном рынка. Включено — переключает профиль сам. Выключено — присылает предложение в Telegram." sub={seasonAuto ? "сам" : "спросит в Telegram"}>
        <Toggle brand on={seasonAuto} label="Авто-сезон" onChange={(on) => void actions.patchConfig({ SEASON_SWITCH_MODE: on ? "auto" : "alert" })} />
      </IRow>
    </article>
  );
}

// ── Стратегии ─────────────────────────────────────────────────────────────────

/** Кто принимает решение о сделке: от этого зависит, насколько важны стратегии. */
const MODE_ROLE: Record<string, { title: string; text: string }> = {
  local: { title: "Стратегии", text: "" },
  ai: {
    title: "Запасные стратегии и подсказки для AI",
    text: "Сделку решает AI. Включённые стратегии он видит как типы сетапов и подписывает ими сделки, но код стратегий не запускает. Сами стратегии торгуют, только если включён запасной путь и AI недоступен.",
  },
  hybrid: {
    title: "Запасные стратегии и подсказки для AI",
    text: "Сделку решает AI, а когда нейросеть SAC докажет, что точнее, — вместе с ней. Включённые стратегии AI видит как подсказку, а нейросеть их не использует вовсе.",
  },
  dqn: {
    title: "Запасные стратегии",
    text: "Сделку решает нейросеть SAC и стратегии не использует. Они нужны только если включить запасной путь ниже: тогда бот торгует по ним, пока модель SAC не загружена.",
  },
};

/** Цифры бэктеста и live — низ подсказки. */
const stratNums = (s: Strategy): string => {
  const bt = s.backtest;
  const parts = [
    bt?.trades ? `бэктест: в плюс ${fmtN(bt.win_rate * 100, 0)}%, сделок ${fmtN(bt.trades, 0)}, Sharpe ${bt.sharpe.toFixed(2)}` : "бэктеста нет",
    s.live ? `у вас: в плюс ${fmtN(s.live.win_rate * 100, 0)}%, сделок ${s.live.trades}` : "",
    s.markets === "futures" ? "только фьючерсы" : "",
  ];
  return parts.filter(Boolean).join(" · ");
};

/** Подсказка стратегии: откуда взялась, как считает и что показала. */
function StratTip({ s }: { s: Strategy }) {
  const [from, how] = STRATEGY_INFO[s.name] ?? ["", ""];
  return (
    <span className="st-tip">
      <b>{stratName(s.name)}</b>
      {how && (
        <span>
          <i>Как считает</i>
          {how}
        </span>
      )}
      {from && (
        <span>
          <i>Откуда</i>
          {from}
        </span>
      )}
      <small>{stratNums(s)}</small>
    </span>
  );
}

/** Стратегии: список включённых; любую из остальных находит поиск. Цифры — в подсказке строки. */
export function StrategiesCard() {
  const all0 = useStore((s) => s.strategies);
  const marketSpot = useStore((s) => cfg<string>(s.config, "MARKET_TYPE", "linear") === "spot");
  const mode = useStore((s) => s.bot?.mode ?? "ai");
  const readiness = useStore((s) => s.modeReadiness?.[s.bot?.mode ?? "ai"] ?? null);
  const fallback = useStore((s) => cfg<boolean>(s.config, "LOCAL_FALLBACK", false));
  const [q, setQ] = useState("");
  const [showAll, setShowAll] = useState(false);
  // На споте нет шортов: стратегии «только фьючерсы» там не работают и не показываются.
  const market = marketSpot ? "spot" : "futures";
  const strategies = all0.filter((s) => s.markets === "both" || s.markets === market);
  const needle = q.trim().toLowerCase();
  // По умолчанию — только включённые; «Все» или поиск показывают остальные (включённые — первыми).
  const rows = (needle ? strategies.filter((s) => stratName(s.name).toLowerCase().includes(needle) || s.name.includes(needle)) : showAll ? strategies : strategies.filter((s) => s.enabled)).sort(
    (a, b) => Number(b.enabled) - Number(a.enabled) || (b.backtest?.sharpe ?? -9) - (a.backtest?.sharpe ?? -9),
  );
  // «Все» — это все стратегии рынка; при поиске — только найденные.
  const target = needle ? rows : strategies;
  const on = strategies.filter((s) => s.enabled).length;
  const tested = strategies.filter((s) => s.backtest && s.backtest.trades > 0);
  const edge = tested.filter((s) => s.backtest!.trades >= 100 && s.backtest!.sharpe > 0);
  const role = MODE_ROLE[mode] ?? MODE_ROLE.ai;
  return (
    <article className="card">
      <div className="card-h">
        <h2>{role.title}</h2>
        <span className="pill sp">
          включено {on} из {strategies.length}
        </span>
      </div>
      {readiness && !readiness.ready && (
        <div className="honest">
          {Icon.warn}
          <div>
            <b>Выбранный режим сейчас не принимает решений:</b> {readinessReason(readiness.reason)}.
          </div>
        </div>
      )}
      {mode !== "local" && (
        <div className="row-tgl">
          <span>
            Запасной путь <Q tip="Срабатывает, только если AI или SAC не отвечают. Тогда бот торгует по включённым стратегиям. Выключено: новых сделок нет, открытые позиции бот ведёт дальше." />
          </span>
          <Toggle on={fallback} label="Запасной путь при недоступности AI или SAC" onChange={(v) => void actions.patchConfig({ LOCAL_FALLBACK: v })} />
        </div>
      )}
      {!tested.length && <p className="note-soon">Бэктест ещё не запускали: оценки стратегий появятся после него (вкладка «Обучение»).</p>}
      {tested.length > 0 && !edge.length && (
        <p className="note-soon">Бэктест: ни одна из {tested.length} стратегий не показала устойчивого преимущества. Пока его нет, держите Paper.</p>
      )}
      {/* Какие показывать — наверху, чтобы длинный список «Все» сворачивался одним нажатием. */}
      <Seg
        className="full st-view"
        value={showAll ? "all" : "on"}
        options={[
          ["on", `Включённые ${on}`],
          ["all", `Все ${strategies.length}`],
        ]}
        label="Какие стратегии показать"
        onChange={(v) => setShowAll(v === "all")}
      />
      <input
        className="inp strat-find"
        type="search"
        value={q}
        onChange={(e) => setQ(e.target.value)}
        placeholder={`Найти и включить стратегию (всего ${strategies.length})`}
        aria-label="Найти стратегию"
        autoComplete="off"
      />
      <div className="btn-row st-all">
        <button className="btn" type="button" disabled={!target.some((s) => !s.enabled)} onClick={() => void actions.setStrategies(target.filter((s) => !s.enabled).map((s) => s.name), true)}>
          <CheckSquare />
          {needle ? "Выделить найденные" : "Выделить все"}
        </button>
        <button className="btn" type="button" disabled={!target.some((s) => s.enabled)} onClick={() => void actions.setStrategies(target.filter((s) => s.enabled).map((s) => s.name), false)}>
          <Square />
          {needle ? "Снять найденные" : "Снять все"}
        </button>
        <button className="btn" type="button" title="Включить основные стратегии, экспериментальные выключить" onClick={() => void actions.resetStrategies()}>
          Только основные
        </button>
      </div>
      {/* Плитки: значок типа стратегии и название; клик включает и выключает. Откуда она и как считает — в подсказке. */}
      <div className="st-grid" role="group" aria-label="Стратегии">
        {rows.map((s) => {
          const bt = s.backtest;
          const st = !bt || !bt.trades ? "" : bt.trades < 100 ? "" : bt.sharpe > 0 ? "ok" : "warn";
          return (
            <button
              key={s.name}
              type="button"
              className={`st-tile${s.enabled ? " on" : ""}`}
              aria-pressed={s.enabled}
              aria-description={(STRATEGY_INFO[s.name] ?? []).join(" ")}
              onPointerEnter={(e) => e.pointerType === "mouse" && showTip(<StratTip s={s} />, e.currentTarget.getBoundingClientRect(), e.currentTarget)}
              onPointerLeave={hideTip}
              onFocus={(e) => e.currentTarget.matches(":focus-visible") && showTip(<StratTip s={s} />, e.currentTarget.getBoundingClientRect(), e.currentTarget)}
              onBlur={hideTip}
              onClick={() => void actions.setStrategy(s.name, !s.enabled)}
            >
              <span className="st-ico" aria-hidden="true">
                {strategyIcon(s.name)}
              </span>
              <b>{stratName(s.name)}</b>
              {s.experimental && <i className="st-exp">эксп.</i>}
              {st && <i className={`st-bt ${st}`} aria-hidden="true" />}
            </button>
          );
        })}
        {!rows.length && <p className="empty">{needle ? "Ничего не нашлось." : "Ни одной включённой стратегии."}</p>}
      </div>
    </article>
  );
}

// ── Выход из сделки ───────────────────────────────────────────────────────────

const TP_AT: readonly (readonly [number, string])[] = [
  [0.5, "50%"],
  [0.6, "60%"],
  [0.75, "75%"],
];
const TP_PART: readonly (readonly [number, string])[] = [
  [0.3, "30%"],
  [0.5, "50%"],
  [0.7, "70%"],
];
const TRAIL: readonly (readonly [number, string])[] = [
  [0.5, "0.5 × ATR"],
  [1, "1 × ATR"],
  [1.5, "1.5 × ATR"],
  [2, "2 × ATR"],
];
const preset = (v: number, opts: readonly (readonly [number, string])[]) => opts.find(([x]) => Math.abs(x - v) < 1e-9)?.[0] ?? null;
const pctOf = (v: number) => `${+(v * 100).toFixed(1)}%`;

/** Частичная фиксация прибыли и трейлинг — ровно так, как их делает PositionMonitor. */
export function TrackCard() {
  const c = useStore((s) => s.config);
  const schema = useStore((s) => s.schema);
  const setTab = useStore((s) => s.setTab);
  const on = cfg(c, "PARTIAL_TP_ENABLED", true);
  const at = cfg(c, "PARTIAL_TP_TRIGGER", 0.6);
  const part = cfg(c, "PARTIAL_TP_FRACTION", 0.5);
  const trail = cfg(c, "TRAILING_STOP_ATR_MULT", 1);
  // Эти параметры бот читает при запуске — честно говорим, что нужен перезапуск.
  const restart = schema.some((d) => (d.key.startsWith("PARTIAL_TP_") || d.key === "TRAILING_STOP_ATR_MULT") && !d.hot);
  return (
    <article className="card">
      <div className="card-h">
        <h2>Выход из сделки</h2>
        {restart && <span className="tag rst sp">после перезапуска</span>}
      </div>
      <IRow
        icon={<Target />}
        title="Частичная фиксация прибыли"
        tip="Когда цена проходит заданную часть пути до тейк-профита, бот закрывает часть позиции и переносит стоп-лосс на цену входа (безубыток). Остаток идёт к тейк-профиту; если цена развернётся — закроется около цены входа."
        sub={on ? `на ${pctOf(at)} пути закрыть ${pctOf(part)}, стоп в безубыток` : "выключена"}
      >
        <Toggle on={on} label="Частичная фиксация прибыли" onChange={(v) => void actions.patchConfig({ PARTIAL_TP_ENABLED: v })} />
      </IRow>
      {on && (
        <>
          <div className="field">
            <div className="field-h">
              <span>Когда фиксировать — пройдено пути до тейк-профита</span>
            </div>
            <Seg className="full" value={preset(at, TP_AT)} options={TP_AT} onChange={(v) => void actions.patchConfig({ PARTIAL_TP_TRIGGER: v })} label="Когда фиксировать" />
          </div>
          <div className="field">
            <div className="field-h">
              <span>Какую часть позиции закрыть</span>
            </div>
            <Seg className="full" value={preset(part, TP_PART)} options={TP_PART} onChange={(v) => void actions.patchConfig({ PARTIAL_TP_FRACTION: v })} label="Какую часть закрыть" />
          </div>
        </>
      )}
      <div className="field">
        <div className="field-h">
          <span>
            Отступ трейлинг-стопа <Q tip="Стоп-лосс подтягивается за ценой на это расстояние в ATR — среднем ходе цены за свечу. Меньше — выход раньше, больше — сделке больше места." />
          </span>
          {preset(trail, TRAIL) === null && <span className="pill sp">сейчас {trail} × ATR</span>}
        </div>
        <Seg className="full" value={preset(trail, TRAIL)} options={TRAIL} onChange={(v) => void actions.patchConfig({ TRAILING_STOP_ATR_MULT: v })} label="Отступ трейлинг-стопа" />
      </div>
      <IRow icon={<Crosshair />} title="Трейлинг у отдельной позиции" sub="выключается в карточке позиции">
        <button className="btn" type="button" onClick={() => setTab("terminal")}>
          Позиции
        </button>
      </IRow>
    </article>
  );
}
