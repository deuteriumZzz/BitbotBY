// Выбор модели AI: у каждой свой значок — быстрая, сбалансированная или умная.
// Место модели в линейке поставщика приходит с сервера (bitbot.config.ai_providers: Model.tier).

import { CaretDown } from "@phosphor-icons/react";
import { useState } from "react";

import { svg } from "../components/icon";
import { Q } from "../components/tooltip";
import type { AiModel, AiProvider } from "../lib/types";
import { actions } from "../store/actions";

const TIER = {
  // Молния и след скорости
  fast: {
    name: "Быстрая",
    about: "отвечает сразу, тратит мало",
    icon: svg(
      <>
        <path d="M14.5 3 8 13h4.5L11 21l8-11.5h-5z" fill="currentColor" strokeLinejoin="round" />
        <path d="M2 8h4.5M1.5 12h3M2.5 16H6" />
      </>,
    ),
  },
  // Стрелка прибора ровно посередине
  mid: {
    name: "Сбалансированная",
    about: "и скорость, и качество",
    icon: svg(
      <>
        <path d="M3 17a9 9 0 0 1 18 0" />
        <path d="M12 17V10" strokeWidth={2.6} />
        <circle cx="12" cy="17" r="1.8" fill="currentColor" />
        <path d="M5.8 10.8 4.6 9.6M18.2 10.8l1.2-1.2" />
      </>,
    ),
  },
  // Много связей сходятся в одной мысли
  smart: {
    name: "Умная",
    about: "сильнее всех, но думает дольше",
    icon: svg(
      <>
        <path d="M12 12 5 6M12 12l7-6M12 12l-8 4M12 12l8 4M12 12v8" />
        <circle cx="12" cy="12" r="3.2" fill="currentColor" />
        <circle cx="5" cy="5.5" r="1.7" fill="currentColor" />
        <circle cx="19" cy="5.5" r="1.7" fill="currentColor" />
        <circle cx="3.8" cy="16.2" r="1.7" fill="currentColor" />
        <circle cx="20.2" cy="16.2" r="1.7" fill="currentColor" />
        <circle cx="12" cy="20.5" r="1.7" fill="currentColor" />
      </>,
    ),
  },
} as const;

function Face({ id, m }: { id: string; m?: AiModel }) {
  const t = m && TIER[m.tier];
  return (
    <>
      <span className={`mdl-i ${m?.tier ?? "own"}`} aria-hidden="true">
        {t?.icon ?? TIER.mid.icon}
      </span>
      <span className="mdl-t">
        <b>{id}</b>
        <small>
          {t ? `${t.name}: ${t.about}` : "задана вручную"}
        </small>
      </span>
      {(m?.recommended || m?.free) && (
        <span className="mdl-p">
          {m.recommended && <i className="rec">рекомендуем</i>}
          {m.free && <i>бесплатно</i>}
        </span>
      )}
    </>
  );
}

export function ModelPicker({ p }: { p: AiProvider }) {
  const [open, setOpen] = useState(false);
  const cur = p.models.find((m) => m.id === p.model);
  const pick = (id: string) => {
    setOpen(false);
    if (id !== p.model) void actions.putAiChain({ models: { [p.id]: id } }, `Модель ${p.name}: ${id}`);
  };
  return (
    <div className="mdl" data-open={open}>
      <button type="button" className="mdl-b" aria-expanded={open} aria-label={`Модель ${p.name}: ${p.model}. Выбрать другую`} onClick={() => setOpen(!open)}>
        <Face id={p.model} m={cur} />
        <CaretDown className="mdl-c" weight="bold" aria-hidden="true" />
      </button>
      <div className="fold" data-open={open}>
        <div>
          <div className="mdl-l" role="radiogroup" aria-label={`Модели ${p.name}`}>
            {p.models.map((m) => (
              <button key={m.id} type="button" role="radio" aria-checked={m.id === p.model} tabIndex={open ? 0 : -1} className="mdl-b" onClick={() => pick(m.id)}>
                <Face id={m.id} m={m} />
              </button>
            ))}
          </div>
          <p className="note-soon">
            Значок — место модели в линейке {p.name}, а не наш замер. <Q tip="Кто угадывает рынок лучше, видно только по делу: «Аналитика → Честность прогнозов» сверяет каждый прогноз с ценой." />
          </p>
        </div>
      </div>
    </div>
  );
}
