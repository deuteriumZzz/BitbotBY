// Типы ответов API и событий WebSocket — контракт с backend/bitbot/api/routers.

export type Side = "long" | "short";
export type Period = "24h" | "7d" | "30d" | "all";
export type Tab = "terminal" | "bots" | "learn" | "stats" | "journal" | "settings" | "me";
/** Раздел кабинета. */
export type CabPane = "main" | "exchange" | "safety" | "alerts" | "people";
/** Узел конвейера решений во вкладке «Бот». */
export type BotNode = "scan" | "strat" | "ai" | "sac" | "risk" | "order" | "track";

/** Шаг решения на узле (src/decision_trace.py): true — пропустил дальше, false — остановил, null — пропущен. */
export interface TraceStep {
  node: BotNode;
  ok: boolean | null;
  text: string;
}

/** Итог последнего цикла по узлам конвейера. */
export interface CycleTrace {
  at: number;
  mode: string;
  state: string;
  nodes: Partial<Record<BotNode, TraceStep>>;
  /** Воронка цикла: сколько монет дошло до каждого этапа. Нет у итогов от старого бота. */
  funnel?: { scanned: number; candidates: number; signals: number; opened: number };
}

export interface Position {
  id: string;
  trade_id: number | string | null;
  symbol: string;
  side: Side;
  entry: number;
  qty: number;
  sl: number;
  tp: number;
  pnl_pct?: number | null;
  partial_tp_done?: boolean;
  trailing?: boolean;
  price?: number;
  /** Почему бот открыл позицию: стратегия, уверенность, объяснение. */
  strategy?: string;
  confidence?: number;
  reasoning?: string;
  /** Когда открыта (unix, с); нет у позиций, открытых до обновления. */
  opened_at?: number | null;
  /** Шаги решения по узлам конвейера; нет у позиций, открытых до этапа 2. */
  trace?: TraceStep[];
}

/** Состояние защиты и наблюдения (Redis bot:ops_status, пишет bitbot.workers.ops.ops_status). */
export interface OpsStatus {
  mode: "paper" | "live";
  prompt_version: string;
  flags: Record<string, boolean>;
  forecaster: string;
  ws: { streams: number; silent: string[]; reconnects: number; lag_p99_ms: number | null; gaps: number } | null;
  backup: { ok: boolean; at: string; path: string | null; error: string | null } | null;
  /** 0 — норма, 1–4 — аварийный уровень. */
  emergency: number;
  /** Последняя сверка с биржей (только live): проблемы вида "untracked:BTC/USDT". */
  reconcile?: { at: number; problems?: string[]; pending_orders?: number; error?: boolean } | null;
  /** Что станет со счётом при BTC −20% (down) и +20% (up); loss_pct — худшее, доля капитала. */
  stress?: { down: number; up: number; loss_pct: number; n: number; equity?: number } | null;
  /** SAC против AI на одних и тех же вопросах: доли верных ответов; votes — есть ли у неё голос в Hybrid. null — модели нет. */
  duel?: { n: number | null; need: number | null; sac: number | null; ai: number | null; proven: boolean | null; votes: boolean } | null;
  /** Оркестратор AI за сутки: циклов, из них без запроса, монет увидел и о скольких спросил. */
  orchestrator?: { cycles: number; skipped: number; seen: number; asked: number } | null;
  ts: string;
}

export interface BotState {
  bot: {
    alive: boolean;
    paused: boolean;
    /** Первый запуск: бот на паузе и ждёт, пока его настроят и включат. */
    first_run?: boolean;
    /** Ждёт «Запустить» после запуска: launch, crash, crashes; null — не ждёт. */
    hold?: string | null;
    paper: boolean;
    mode: string;
    profile: string | null;
    /** Провайдер AI, который ответил последним. */
    ai?: string | null;
  };
  balance: number;
  /** Капитал на 00:00 UTC — от него бот считает дневной лимит убытка; null — день ещё не начат. */
  day_ref?: { date: string; balance: number } | null;
  slots: { used: number; max: number };
  positions: Position[];
  /** Сезон рынка и индекс Страха/Жадности; null, пока бот их не загрузил. */
  market?: { season: Season | null; fear_greed: FearGreed | null };
  /** Итог последнего цикла; null — бот ещё не прошёл цикл после обновления. */
  cycle?: CycleTrace | null;
  /** Готовность режимов решать: reason — код причины, пусто если готов; null — бот ещё не публиковал. */
  mode_readiness?: Record<string, { ready: boolean; reason: string }> | null;
  /** Что включено и как работает наблюдение; null — бот ещё не публиковал. */
  ops_status?: OpsStatus | null;
  /** Последний пост доверенного канала Telegram; null — постов ещё не было. */
  trusted?: TrustedPost | null;
  timestamp: string;
}

/** Пост доверенного канала (событие trusted.post): вход или почему нет, и сколько прошло от поста до ордера. */
export interface TrustedPost {
  channel: string;
  /** Пусто — монету не разобрали. */
  symbol: string;
  side: "buy" | "sell" | "";
  ok: boolean;
  reason: string;
  latency_s: number;
  at: number;
  text: string;
}

export interface Season {
  /** altcoin — альтсезон, bluechip — сезон BTC, meme — мем-сезон, null — нейтрально. */
  signal: "altcoin" | "bluechip" | "meme" | null;
  altcoin_index: number | null;
  btc_dominance: number | null;
  btc_30d: number | null;
  checked_at: number;
}

export interface FearGreed {
  value: number;
  label: string;
}

/** Профиль рынка во вкладке «Обучение»: у каждого своя модель, таймфрейм и число монет. */
export interface ProfileInfo {
  id: string;
  label: string;
  timeframe: string;
  train_top_n: number;
  model_path: string;
  model_exists: boolean;
  /** Есть прежняя версия этой модели — её можно вернуть. */
  can_rollback: boolean;
  trained_at: string | null;
  active: boolean;
}

export interface Metrics {
  period: Period;
  n: number;
  net: number;
  fees: number;
  realized: number;
  win_rate: number | null;
  profit_factor: number | null;
  avg_win: number | null;
  avg_loss: number | null;
  rr: number | null;
  max_drawdown_pct: number;
  sharpe: number | null;
  /** Календарных дней в расчёте Sharpe (с пустыми днями). */
  sharpe_days?: number;
}

export interface ExecutionMetrics {
  period: Period;
  /** Paper: цена и время исполнения симулированы. */
  simulated: boolean;
  n: number;
  min_n: number;
  /** null, пока n < min_n. */
  latency_ms_avg: number | null;
  /** %, плюс — хуже для сделки. */
  slippage_pct_avg: number | null;
  slippage_pct_worst: number | null;
}

export interface DailyRow {
  date: string;
  net: number;
  fees: number;
  trades: number;
}

export interface Strategy {
  name: string;
  /** Где применима: spot — только лонг, futures — нужны шорты, both — везде. */
  markets: "spot" | "futures" | "both";
  /** Тип логики: trending — тренд, ranging — возврат к средней, volatile — пробой и всплески. */
  type?: string;
  /** Добавлена без доказанного преимущества; выключена по умолчанию. */
  experimental?: boolean;
  enabled: boolean;
  backtest: { win_rate: number; trades: number; sharpe: number } | null;
  live: { win_rate: number; trades: number; ev: number } | null;
}

export interface SettingDef {
  key: string;
  group: string;
  label: string;
  type: "int" | "float" | "pct" | "bool" | "choice" | "str";
  default: unknown;
  min: number | null;
  max: number | null;
  step: number | null;
  unit: string;
  options: { value: string; label: string }[];
  hint: string;
  readonly: boolean;
  hot: boolean;
  /** Видно в «Все параметры» без «Показать расширенные». */
  basic: boolean;
}

export type ConfigValues = Record<string, { value: unknown; source: string }>;

/** Пресет риска из бота (GET /api/risk/presets) — те же значения, что у Telegram /risk. */
export interface RiskPreset {
  MAX_POSITIONS: number;
  RISK_PER_TRADE: number;
  DRAWDOWN_SCALE_ENABLED: boolean;
  LEVERAGE_MODE: "fixed" | "volatility" | "full";
}

/** Фоновая задача бота. Прогресс приходит событиями job.progress, итог — job.done. */
export type JobId = "backtest" | "train" | "tune" | "alpha_report" | "live_divergence" | "ai_isolation" | "forecast_report";

/** Проверка нейросети на отрезках истории, которых она не видела; после всех издержек. */
export interface SacMetrics {
  /** Типичная монета за все отрезки, %: нейросеть и «купить и держать». */
  sac_pct?: number | null;
  bh_pct?: number | null;
  /** То же на монетах, которых не было в обучении. */
  unseen_pct?: number;
  /** Новая и прежняя модели на последнем отрезке — для сравнения. */
  cmp_pct?: number;
  prev_pct?: number | null;
  coins?: number;
  coins_profit?: number;
  folds?: { from: number; to: number; sac_pct: number; bh_pct: number; win: boolean }[];
  folds_won?: number;
  /** Обыграла рынок, и это не случайность. */
  passed?: boolean;
  reasons?: string[];
  /** Доля времени в сделке. */
  in_market?: number;
  trades?: number;
  stops?: number;
  worse?: boolean;
}

export interface JobDone extends Omit<SacMetrics, "coins"> {
  ok: boolean;
  error?: string;
  // бэктест
  n?: number;
  months?: number;
  timeframe?: string;
  coins?: number;
  /** У скольких стратегий хватило сделок, чтобы судить. */
  enough?: number;
  /** Сколько прошли проверку на случайность с поправкой на перебор стратегий. */
  significant?: number;
  best?: { strategy: string; sharpe: number; trades: number } | null;
  /** Когда закончилась, секунды. */
  at?: number;
  // обучение, тюнинг SAC и бэктест: какой профиль и рынок
  profile?: string;
  market?: string;
  // отчёты
  output?: string;
}

export interface JobState {
  running: boolean;
  /** Последнее событие прогресса: pct, eta_min, step/total, trial, symbol, strategy… */
  info: Record<string, unknown>;
  done?: JobDone;
}

/** `GET /api/jobs`: занятые группы (sac, backtest, …), прогресс и итоги последних запусков. */
export interface JobsStatus {
  running: Record<string, string>;
  progress: Partial<Record<"backtest" | "train" | "tune", Record<string, unknown> | null>>;
  profiles: ProfileInfo[];
  /** Итог последнего запуска каждой задачи (хранит бот). */
  last?: Partial<Record<JobId, JobDone>>;
}

/** Запись журнала изменений настроек (`GET /api/config/history`). */
export interface ConfigHistoryItem {
  ts: number;
  by: string;
  changes: { key: string; label: string; old: unknown; new: unknown }[];
}

export interface Alert {
  kind: string;
  label: string;
  enabled: boolean;
  cooldown_min: number;
  /** critical — приходит всегда, даже в тихие часы. */
  level?: "critical" | "trade" | "info";
}

/** «Что с ботом»: разбор периода (bitbot.ops.diagnose). */
export interface Diagnosis {
  days: number;
  findings: { level: "ok" | "info" | "warn" | "bad"; area: string; title: string; text: string }[];
  timeline: { at: string; kind: "gap" | "start" | "stop" | "crash" | "setting"; text: string }[];
  uptime: number;
}
/** Запрос к AI в журнале; вопрос и ответ приходят по одной записи. */
export interface AiLogRow {
  id: string;
  ts: string;
  provider: string;
  model: string;
  status: string;
  error?: string;
  symbols?: string[];
  signals?: { symbol: string; action: string; confidence: number }[];
  dropped?: { symbol: string | null; why: string[] }[];
}
export interface AiLogFull extends AiLogRow {
  prompt: string;
  answer: string;
}

/** Отбор монет профиля: оборот в $ и движение в % за сутки; 0 — без предела. */
export interface CoinPick {
  n: number;
  min_volume: number;
  max_volume: number;
  min_range: number;
  max_range: number;
}
export type CoinPicks = Record<string, { pick: CoinPick; default: CoinPick }>;
/** Что взял бы профиль по рынку сейчас; fit — сколько монет прошло пределы. */
export interface CoinPreview {
  profile: string;
  fit: number;
  coins: CoinRow[];
  /** Монеты этого же профиля, которые сегодня не берём из-за движения. */
  out: CoinRow[];
  out_n: number;
  /** Сколько монет биржи в каждом профиле; каждая ровно в одном. */
  classes: Record<string, number>;
}
export interface CoinRow {
  symbol: string;
  volume: number;
  range: number;
}

export interface Symbols {
  forced: string[];
  excluded: string[];
  /** Стейблкоины — исключены всегда, встроено в бота. */
  builtin?: string[];
}

export interface SecretField {
  env: string;
  label: string;
  secret: boolean;
  optional: boolean;
  /** Подсказка под названием поля: формат, где взять, предупреждения. */
  hint?: string;
  placeholder?: string;
  set: boolean;
  last4: string | null;
  value: string | null;
}

export interface SecretItem {
  service: string;
  name: string;
  group: string;
  fields: SecretField[];
  model: { env: string; value: string | null } | null;
  /** Только у X/Twitter: сохранённые аккаунты для обхода официального API (без паролей). */
  accounts?: { login: string; email: string }[];
  /** Только у памп-каналов Telegram: вход по коду выполнен, сессия лежит в хранилище. */
  signed_in?: boolean;
  status: "ok" | "warn" | "bad" | "unset" | "unchecked";
  message: string;
  checked_at: number | null;
  /** Bybit: что ответила биржа о правах ключа; null — ещё не спрашивали. */
  facts?: { withdraw: boolean; trade: boolean; ip_bound: boolean; until: string | null } | null;
}

/** Шаг входа в Telegram для чтения каналов (`POST /api/secrets/telethon/*`). */
export type TgStep = { step: "code"; via: "app" | "sms" } | { step: "password" } | ({ step: "done" } & SecretItem);

/** Что бот делает с каналами Telegram (`GET /api/secrets/telethon/status`). */
export interface TgStatus {
  state: "ok" | "off" | "no_session" | "revoked" | "error" | "stopped" | "unknown";
  message: string;
  at?: number;
  channels?: string[];
  /** Каналы, которые не читаются, и почему. */
  failed?: Record<string, string>;
  window_min?: number;
  /** Постов в окне и сколько из них упоминают монеты текущего скана (0 — нет данных, а не «нейтрально»). */
  posts?: number;
  mentions?: Record<string, number>;
  /** Каждый канал из настроек: название в Telegram, читается ли, постов в окне, время последнего. */
  per_channel?: Record<string, { title: string; state: "reading" | "failed" | "connecting"; why: string; posts: number; last_at: number | null }>;
}

/** Что уже подключено (`GET /api/setup`): ключи из приложения или .env. */
export interface SetupInfo {
  /** Можно ли сохранять ключи из приложения (задан BITBOT_SECRETS_KEY). */
  keys_in_app: boolean;
  bybit: boolean;
  telegram: boolean;
}

export type SetupStep = "bybit" | "telegram" | "ai" | "risk" | "mode";

/** Закрытая сделка из журнала (`GET /api/journal`). */
export interface JournalTrade {
  id: number;
  symbol: string;
  side: Side;
  strategy: string;
  confidence: number;
  entry: number;
  exit: number;
  qty: number;
  /** Чистый результат — уже за вычетом комиссий. */
  pnl: number;
  /** Доля от маржи. */
  pnl_pct: number;
  fees: number;
  opened: string;
  closed: string;
  /** Код причины выхода: tp, sl, trail, manual_app, … */
  reason: string;
  reasoning: string;
  /** Шаги решения; пусто у сделок до этапа 2. */
  trace?: TraceStep[];
}

export interface Journal {
  period: Period;
  limit: number;
  trades: JournalTrade[];
}

export interface PendingSignal {
  id: string;
  symbol: string;
  side: Side;
  confidence: number;
  strategy: string;
  entry: number;
  stop_loss: number;
  take_profit: number;
  expires_at: number;
  on_timeout_execute: boolean;
  reasoning?: string;
  backtest: { win_rate: number; trades: number; ev: number };
  live: { win_rate: number; trades: number; ev: number };
}

export interface Candle {
  time: number;
  open: number;
  high: number;
  low: number;
  close: number;
}

export interface Guard {
  kind: string;
  active: boolean;
  detail?: string;
  until?: number;
}

export interface BotEvent {
  type: string;
  ts: number;
  data: Record<string, unknown>;
}

/** Модель SAC профиля и её допуск (`POST /api/model/status`). */
export interface ModelInfo {
  profile: string;
  exists: boolean;
  trained: number | null;
  /** candidate / validated — ждёт допуска; paper / canary / production — допущена; unregistered — не в реестре. */
  stage: string;
  model_id: string | null;
  metrics: SacMetrics;
  /** Закрытых сделок профиля, посчитанных автообучением (0, пока оно выключено). */
  trades?: number;
}

export interface ModelsStatus {
  models: ModelInfo[];
  paper: boolean;
}

/** Табло честности AI (`GET /api/ai/scoreboard`): сбываются ли прогнозы лучше монетки. */
export interface ScoreKind {
  n: number;
  /** Доля исходов «вверх» (прогнозы) или «тейк раньше стопа» (сделки). */
  hit_rate: number;
  brier: number;
  brier_base: number;
  /** > 0 — точнее, чем «всегда доля исходов»; ≤ 0 — не лучше. */
  skill: number;
  verdict: "мало данных" | "лучше монетки" | "не лучше монетки";
}

export interface AiScoreboard {
  updated: string | null;
  providers: Record<string, { forecast?: ScoreKind; trade?: ScoreKind }>;
  min_n: number;
}

/** Данные для мета-модели (`GET /api/meta/status`). */
export interface MetaStatus {
  have: number;
  need: number;
  wins: number;
  last: string | null;
  /** Закрытые сделки без записи решения в журнале (доверенные каналы и т. п.). */
  unmatched: number;
  not_recorded: number;
  /** Корзины уверенности: сколько обещал сигнал и сколько сделок вышло в плюс. */
  bins?: { n: number; promised: number; won: number }[];
  /** Доля прибыльных сделок, при которой бот выходит в ноль. */
  break_even?: number | null;
  /** Уверенность точнее, чем «всегда средняя частота». */
  honest?: boolean | null;
  /** Мета-модель прошла проверку и может решать. */
  ready?: boolean;
}

export interface CommandResult {
  ok: boolean;
  error?: { code: string; message: string };
  [k: string]: unknown;
}

// ── AI-провайдеры (GET /api/ai) ───────────────────────────────────────────────

export interface AiModel {
  id: string;
  free: boolean;
  strong: boolean;
  recommended: boolean;
  /** Место в линейке поставщика: быстрая, сбалансированная, умная. */
  tier: "fast" | "mid" | "smart";
}

export interface AiProvider {
  id: string;
  name: string;
  note: string;
  signup: string;
  free_tier: boolean;
  key_optional: boolean;
  url_label: string;
  key_set: boolean;
  url_ok: boolean;
  usable: boolean;
  model: string;
  model_source: "app" | "env" | "catalog";
  free: boolean;
  strong: boolean;
  models: AiModel[];
  verified: string;
  status: string;
  cooldown_until: number | null;
  calls_today: number;
  tokens_today: number;
}

export interface AiState {
  last: string;
  providers: AiProvider[];
  chain: { provider: string; model: string }[];
}

export interface AiChainChanges {
  /** Провайдер → модель, выбранная в «Профи». */
  models?: Record<string, string>;
}

// ── Люди с доступом (bitbot/storage/people.py) ───────────────────────────────

export interface Person {
  id: string;
  name: string;
  /** Ник из приглашения. */
  username: string;
  state: "invited" | "waiting" | "active" | "blocked" | "burned" | "expired";
  until: number | null;
  invite_until: number | null;
  /** Telegram ID уже известен: доступ можно вернуть без новой ссылки. */
  tg_bound: boolean;
  tg_name: string;
  tg_username: string;
  asked: number | null;
  last_login: number | null;
}
export interface People {
  /** Имя Telegram-бота; null — бот не подключён, приглашать некуда. */
  bot: string | null;
  /** У приложения есть https-адрес: кабинет откроется с телефона. */
  online: boolean;
  people: Person[];
}
export interface Me {
  role: "admin" | "member";
  name?: string;
  until?: number | null;
}
/** Имя, ник и фото из Telegram. */
export interface Profile {
  name: string | null;
  username: string | null;
  photo: string | null;
}
export interface Session {
  id: string;
  device: string;
  at: number;
  current: boolean;
}
export interface Signin {
  code: string;
  secret: string;
  number: number;
  url: string;
  expires_in: number;
}
