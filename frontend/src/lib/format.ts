import type { OpsStatus } from "./types";

// Числа в стиле терминала: узкий неразрывный пробел между разрядами, точка в дробной части.

export const fmtN = (n: number, d = 2): string =>
  Math.abs(n)
    .toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d })
    .replace(/,/g, " ");

export const sign = (n: number, withPlus = true): string =>
  n < 0 ? "−" : withPlus && n > 0 ? "+" : "";

export const usd = (n: number, withPlus = true): string => `${sign(n, withPlus)}$${fmtN(n)}`;

/** Знаков после точки по величине цены: 64210.00, 182.40, 3.842, 0.00001020. */
export const priceDecimals = (p: number): number =>
  p > 0 ? Math.min(10, Math.max(2, 3 - Math.floor(Math.log10(p)))) : 2;

export const price = (p: number): string => fmtN(p, priceDecimals(p));

export const pct = (n: number, d = 2): string => `${sign(n)}${fmtN(n, d)}%`;

export const arrow = (n: number): string => (n > 0 ? "▲" : n < 0 ? "▼" : "•");

export const tone = (n: number): "up" | "down" | "" => (n > 0 ? "up" : n < 0 ? "down" : "");

/** Русское множественное число: plural(3, ["сделка", "сделки", "сделок"]). */
export function plural(n: number, forms: [string, string, string]): string {
  const a = Math.abs(n) % 100;
  const b = a % 10;
  if (a > 10 && a < 20) return forms[2];
  if (b > 1 && b < 5) return forms[1];
  if (b === 1) return forms[0];
  return forms[2];
}

export const hhmm = (d: Date = new Date()): string => d.toTimeString().slice(0, 5);

export const base = (symbol: string): string => symbol.split("/")[0];

// Причины выхода из сделки (коды бота → по-русски). Динамический выход приходит
// текстом вида «signal_reversal SELL conf=0.72» — узнаём по первому слову.
const EXIT_REASON: Record<string, string> = {
  tp: "по тейк-профиту",
  sl: "по стоп-лоссу",
  trail: "по трейлинг-стопу",
  manual_app: "вручную",
  telegram_closeall: "командой «закрыть всё»",
  emergency: "аварийно",
  hard_drawdown: "защита от просадки",
  atr_spike: "всплеск волатильности",
  dynamic_exit: "по сигналу на выход",
  signal_reversal: "сигнал развернулся",
  sac_exit: "нейросеть решила выйти",
  regime_flip: "рынок развернулся против позиции",
  funding: "перегрев по фандингу",
  fear_greed: "крайний страх или жадность на рынке",
  long_liquidation: "каскад ликвидаций",
  short_squeeze: "каскад ликвидаций",
};

/** Почему режим не принимает решений (коды из backend/bitbot/domain/trading_modes.py). */
const READINESS_REASON: Record<string, string> = {
  sac_model_missing: "модель SAC не загружена — пока её нет, новых сделок в этом режиме не будет",
  sac_not_approved:
    "модель SAC загружена, но не допущена реестром (в Paper нужна стадия paper и выше, в Live — только production)",
  ai_unavailable: "AI недоступен — ни один провайдер цепочки не отвечает",
  unknown_mode: "неизвестный режим",
};

/** Функции защиты и наблюдения: [ключ флага, название, что делает, роль, почему выключено].
 *  Роль: act — сама не пускает или делает работу; watch — только смотрит; ai — работает вместе с AI. */
const OPS_FLAG_INFO: Array<[string, string, string, "act" | "watch" | "ai", string]> = [
  ["DATA_QUALITY_GATE", "Нет сделок по плохим данным", "Свечи монеты устарели, битые или с дырами — по ней не входим.", "act", "вход не проверяет свечи"],
  ["FUNDING_IN_PNL", "Плата за удержание в итоге сделки", "Раз в несколько часов фьючерсы списывают или начисляют небольшую плату (funding). В Paper считается по настоящим ставкам биржи, в Live — по выплатам со счёта.", "act", "в Live сначала сверьте с биржей"],
  ["DB_BACKUP_ENABLED", "Копия базы сделок", "Проверенная копия раз в сутки и при запуске бота, хранятся последние 7.", "act", "копий нет"],
  ["AI_SANITIZE_PROMPT", "Очистка новостей для AI", "Убирает из заголовков скрытые команды, чтобы новость не могла управлять AI.", "ai", "новости идут как есть"],
  ["AI_STRICT_VALIDATION", "Строгая проверка ответов AI", "Ответ с лишними полями, выдуманной ценой или стопом не с той стороны отбрасывается.", "ai", "ответы не проверяются строго"],
  ["AI_RAG_CONTEXT", "Память решений для AI", "В запрос к AI добавляется, чем кончились похожие решения бота.", "ai", "поможет, когда у AI накопятся сделки"],
  ["WS_SHADOW_ENABLED", "Второй поток цен", "Живой поток Bybit рядом с обычными запросами: сверяет цены и пришлёт тревогу, если поток замолчал. На сделки не влияет.", "watch", "не подключён"],
  ["RISK_GATE_SHADOW", "Вторая проверка риска", "По каждой сделке пишет в журнал, пропустил бы её единый контроль риска. Сделки не блокирует.", "watch", "не ведётся"],
];

/** Защиты для обычного пользователя: [флаг, название, одна фраза, только наблюдает]. Технические флаги — в «Профи». */
const PROTECTIONS: Array<[string, string, string, boolean]> = [
  ["MACRO_BLACKOUT_ENABLED", "Пауза вокруг важных новостей", "Нет новых сделок вокруг решений ФРС и данных по инфляции и занятости — рынок там скачет.", false],
  ["DRAWDOWN_SCALE_ENABLED", "Меньше риск при просадке", "Пока счёт ниже своего пика, сделки становятся меньше.", false],
  ["PARTIAL_TP_ENABLED", "Частичная фиксация прибыли", "По пути к цели часть позиции закрывается, а стоп переносится в безубыток.", false],
  ["LIVE_ALPHA_KILL_ENABLED", "Отключение плохой стратегии", "Стратегия, которая стабильно теряет, выключается до вашего решения.", false],
  ["DATA_QUALITY_GATE", "Нет сделок по старым данным", "Если свечи монеты устарели или с пропусками, по ней не входим.", false],
  ["SAC_REQUIRE_APPROVAL", "Нейросеть — только после допуска", "Обученная модель не торгует, пока вы её не допустите.", false],
  ["DB_BACKUP_ENABLED", "Копия истории сделок", "Раз в сутки — проверенная копия базы сделок.", false],
];

/** Статус защиты словами: работает, только наблюдает или выключено. */
export function protectionLines(ops: OpsStatus): { key: string; label: string; hint: string; state: "ok" | "watch" | "off"; text: string }[] {
  return PROTECTIONS.filter(([k]) => k in ops.flags).map(([key, label, hint, watch]) => {
    const state = !ops.flags[key] ? "off" : watch ? "watch" : "ok";
    return { key, label, hint, state, text: { ok: "работает", watch: "только наблюдает", off: "выключено" }[state] };
  });
}

export interface OpsLine {
  key: string;
  /** Что это: работает со сделками, проверяет AI или только наблюдает. */
  role: "act" | "ai" | "watch";
  label: string;
  hint: string;
  state: "ok" | "watch" | "wait" | "off";
  /** Статус словом. */
  text: string;
  /** Свежие данные или почему выключено. */
  sub: string;
  alarm: boolean;
}

const OPS_STATE = { ok: "работает", watch: "наблюдает", wait: "ждёт AI", off: "выключено" };

/** Готовые к показу строки карточки «Защита и наблюдение». Неизвестные боту флаги пропускаются. */
export function opsSummary(ops: OpsStatus, aiReady: boolean): { lines: OpsLine[]; emergency: number } {
  const w = ops.ws;
  const b = ops.backup;
  const lines = OPS_FLAG_INFO.filter(([k]) => k in ops.flags).map(([key, label, hint, role, why]): OpsLine => {
    const state = !ops.flags[key] ? "off" : role === "watch" ? "watch" : role === "ai" && !aiReady ? "wait" : "ok";
    let sub = state === "off" ? why : state === "wait" ? "включится, когда добавите ключ AI" : "";
    let alarm = false;
    if (key === "WS_SHADOW_ENABLED" && state === "watch" && w) {
      alarm = w.silent.length > 0;
      sub = alarm ? `молчат ${w.silent.length} из ${w.streams} потоков` : `${w.streams} ${plural(w.streams, ["поток", "потока", "потоков"])} в норме${w.lag_p99_ms === null ? "" : `, задержка до ${Math.round(w.lag_p99_ms)} мс`}`;
    }
    if (key === "DB_BACKUP_ENABLED" && state === "ok" && b) {
      alarm = !b.ok;
      sub = b.ok ? `последняя — ${new Date(b.at).toLocaleString("ru-RU", { day: "numeric", month: "long", hour: "2-digit", minute: "2-digit" })}` : `копия не создана: ${b.error ?? "ошибка"}`;
    }
    return { key, role, label, hint, state, text: OPS_STATE[state], sub, alarm };
  });
  return { lines, emergency: ops.emergency };
}

export const readinessReason = (code?: string | null): string =>
  code ? (READINESS_REASON[code] ?? code) : "";

export const exitReason = (code?: string | null): string =>
  code ? (EXIT_REASON[code] ?? EXIT_REASON[code.split(/[\s=]/)[0]] ?? code) : "";

/** Причина сделки без служебных хвостов вроде «[SAC 64%, regime=trending_up]» — они для логов, не для человека. */
export const plainReason = (s: string): string =>
  s
    // Когда AI не дал объяснения, бот пишет служебную строку (signals/combiner.py).
    .replace(/AI\+SAC agree, SAC (\d+%), regime=\S+/, "AI и нейросеть согласны, нейросеть уверена на $1")
    .replace(/\s*\[[^\]]*(?:=|%)[^\]]*\]/g, "")
    .replace(/\s{2,}/g, " ")
    .trim();

/** Уверенность и вероятности — процентами: 0.6 → «60%». */
export const share = (v: number) => `${Math.round(v * 100)}%`;
