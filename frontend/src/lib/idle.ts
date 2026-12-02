// «Почему бот молчит?» — одна причина простыми словами, почему последний цикл не открыл сделку.

import type { BotNode, CycleTrace } from "./types";

export interface IdleInput {
  alive: boolean;
  paused: boolean;
  cycle: CycleTrace | null;
  slots: { used: number; max: number } | null;
  /** TRADING_HOURS: "8-20" в часах UTC, пусто — круглосуточно. */
  hours: string;
  /** Текущий час UTC. */
  hourUtc: number;
  /** Цикл уже идёт (пришло событие cycle), даже если разбор цикла ещё не опубликован. */
  ran?: boolean;
  /** Первый запуск: бот ждёт настройки и включения. */
  firstRun?: boolean;
  /** Почему бот ждёт кнопки после запуска: launch, crash, crashes. */
  hold?: string | null;
}

export interface IdleReason {
  tone: "ok" | "warn" | "bad";
  title: string;
  detail: string;
  /** Шаг цепочки, где это настраивается. */
  node?: BotNode;
}

/** Входит ли час UTC в диапазон «a-b»; диапазон через полночь («22-6») тоже работает. */
export function inHours(hours: string, h: number): boolean {
  if (!hours) return true;
  const [a, b] = hours.split("-").map(Number);
  return a < b ? h >= a && h < b : h >= a || h < b;
}

/**
 * Самое прибыльное окно часов подряд (UTC) по чистому результату за каждый час, в формате TRADING_HOURS.
 * Часы без сделок окно не рвут; null — ни одно окно не в плюсе. Сутки целиком не предлагаем — это и так 24/7.
 */
export function bestWindow(net: number[]): string | null {
  let best = { sum: 0, a: 0, len: 0 };
  for (let a = 0; a < 24; a++) {
    let sum = 0;
    for (let len = 1; len < 24; len++) {
      sum += net[(a + len - 1) % 24];
      if (sum > best.sum || (sum > 0 && sum === best.sum && len > best.len)) best = { sum, a, len };
    }
  }
  return best.len ? `${best.a}-${(best.a + best.len) % 24}` : null;
}

const HOLD: Record<string, string> = {
  launch: "Бот включился, но сам торговлю не начинает.",
  crash: "Был сбой, бот поднялся сам.",
  crashes: "Больше трёх сбоев за час: посмотрите «Аналитика → Что с ботом».",
};

const ORDER: BotNode[] = ["scan", "strat", "ai", "sac", "risk", "order", "track"];

/** null — молчать не о чем: сделка только что открыта. Порядок проверок — от причины, которая перекрывает остальные. */
export function idleReason(x: IdleInput): IdleReason | null {
  if (!x.alive) return { tone: "bad", title: "Бот не отвечает", detail: "Процесс бота не присылает отчёты. Перезапустите его на компьютере или сервере." };
  if (x.paused && x.firstRun)
    return {
      tone: "warn",
      title: "Бот ещё не запущен",
      detail: "Первый запуск: проверьте ключи и риск, затем нажмите «Запустить».",
    };
  if (x.paused && x.hold)
    return {
      tone: "warn",
      title: "Ждёт кнопки «Запустить»",
      detail: `${HOLD[x.hold] ?? HOLD.launch} Открытые сделки он уже ведёт.`,
    };
  if (x.paused) return { tone: "warn", title: "Пауза", detail: "Новых сделок нет, открытые бот ведёт. Продолжить — кнопка «Запустить»." };
  if (!inHours(x.hours, x.hourUtc))
    return {
      tone: "warn",
      title: "Вне часов торговли",
      detail: `Сейчас ${String(x.hourUtc).padStart(2, "0")}:00 UTC, бот открывает сделки с ${x.hours.replace("-", " до ")} UTC.`,
      node: "scan",
    };
  if (x.slots && x.slots.max > 0 && x.slots.used >= x.slots.max)
    return {
      tone: "ok",
      title: "Все слоты заняты",
      detail: `Открыто ${x.slots.used} из ${x.slots.max}. Новая сделка — после закрытия одной из позиций.`,
      node: "risk",
    };
  const c = x.cycle;
  // Цикл идёт, но разбора ещё нет — «запускается» было бы неправдой, а причину назвать нечем.
  if (!c || !Object.keys(c.nodes).length) return x.ran ? null : { tone: "ok", title: "Бот запускается", detail: "Первый цикл — через минуту-две." };
  if (c.nodes.order?.ok) return null;
  const stop = ORDER.map((n) => c.nodes[n]).find((s) => s?.ok === false);
  if (stop) return { tone: "warn", title: "Сделку остановил шаг цепочки", detail: cap(stop.text), node: stop.node };
  const skip = c.nodes.strat?.text.match(/^пропущено: (.+)/);
  if (skip) return { tone: "warn", title: "Защита пропустила цикл", detail: cap(skip[1]), node: "risk" };
  return {
    tone: "ok",
    title: "Подходящих сигналов нет",
    detail: `${cap(c.nodes.scan?.text ?? "рынок просканирован")} — условий для входа не нашлось. Это нормально: бот ждёт.`,
    node: "strat",
  };
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);
