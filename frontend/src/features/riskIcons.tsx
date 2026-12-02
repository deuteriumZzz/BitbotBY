// Свои значки настроек риска: каждый рисует, что делает именно эта настройка, и не повторяется.

import type { ReactNode } from "react";

import { svg } from "../components/icon";

const G: Record<string, ReactNode> = {
  // Плечо под замком: всегда одно
  LEVERAGE: (
    <>
      <rect x="4.5" y="10.5" width="15" height="10.5" rx="2" />
      <path d="M8 10.5V7a4 4 0 0 1 8 0v3.5" />
      <path d="m10 14 4 4M14 14l-4 4" />
    </>
  ),
  // Вниз до пола
  LEVERAGE_MIN: <path d="M4 20.5h16M12 3.5V15M7.5 10.5 12 15l4.5-4.5" />,
  // Вверх до потолка
  LEVERAGE_MAX: <path d="M4 3.5h16M12 20.5V9M7.5 13.5 12 9l4.5 4.5" />,
  // Свеча и размах её движения
  LEVERAGE_TARGET_RISK: (
    <>
      <path d="M7 3v4M7 17v4" />
      <rect x="4" y="7" width="6" height="10" rx="1.2" fill="currentColor" />
      <path d="M15 3h5M17.5 3v18M15 21h5" />
    </>
  ),
  // Баланс падает до черты
  LEVERAGE_DD_THRESHOLD: (
    <>
      <path d="m3 4 5 5 3-2.5 7 9" />
      <path d="M18 10.5v5h-5" />
      <path d="M3 20.5h18" strokeDasharray="2.5 3" />
    </>
  ),
  // Две похожие линии в одном окне
  CORRELATION_WINDOW: (
    <>
      <rect x="2.5" y="4" width="19" height="16" rx="2.5" />
      <path d="M6 11c2-3.4 4-3.4 6-1s4 2.4 6-1M6 16c2-3.4 4-3.4 6-1s4 2.4 6-1" />
    </>
  ),
  // Зазор между ценой покупки и продажи
  MAX_SPREAD_PCT: <path d="M3.5 4h17M3.5 20h17M12 8v8M9.5 10.3 12 8l2.5 2.3M9.5 13.7 12 16l2.5-2.3" />,
  // Наполнено не выше черты
  MAX_POSITION_SIZE: (
    <>
      <path d="M5 3v15a3 3 0 0 0 3 3h8a3 3 0 0 0 3-3V3" />
      <path d="M2.5 9h19" strokeDasharray="2.5 3" />
      <path d="M8.5 13h7v4.5h-7z" fill="currentColor" />
    </>
  ),
  // Убыточная линия перечёркнута
  LIVE_ALPHA_KILL_ENABLED: <path d="m3 5 5 5 3-3 3.5 5M15.5 15.5l5.5 5.5M21 15.5 15.5 21" />,
  // Счёт сделок палочками
  LIVE_ALPHA_KILL_MIN_TRADES: <path d="M5 4.5v15M9.7 4.5v15M14.3 4.5v15M19 4.5v15M2.5 16.5l19-9" />,
  // Столбики ниже нуля
  LIVE_ALPHA_KILL_EV_THRESHOLD: (
    <>
      <path d="M3 7h18" />
      <path d="M5 10.5h3v4H5zM10.5 10.5h3v10h-3zM16 10.5h3v6.5h-3z" fill="currentColor" />
    </>
  ),
};

export const riskIcon = (key: string): ReactNode =>
  G[key] && (
    <i className="set-ico" aria-hidden="true">
      {svg(G[key], 16)}
    </i>
  );
