// Paper и Live одним видом во всём приложении: колба — виртуальные сделки, доллар — настоящие.

import { CurrencyDollar, Flask } from "@phosphor-icons/react";

const MODES = [
  [true, "Paper", "Paper: сделки виртуальные", <Flask key="p" weight="bold" />],
  [false, "Live", "Live: реальные деньги", <CurrencyDollar key="l" weight="bold" />],
] as const;

/** Значок режима: меняется сам вместе со счётом. */
export function ModeMark({ paper }: { paper: boolean }) {
  const [, name, tip, icon] = MODES[paper ? 0 : 1];
  return (
    <em className={`mode-mark ${paper ? "paper" : "live"}`} title={tip} role="img" aria-label={name} key={name}>
      {icon}
    </em>
  );
}

/** Чьи значения показать и править — Paper или Live. Сам режим торговли не переключает. */
export function ModePick({ paper, now, onChange, label }: { paper: boolean; now: boolean; onChange: (paper: boolean) => void; label: string }) {
  return (
    <span className="mode-pick" role="radiogroup" aria-label={label}>
      {MODES.map(([v, name, , icon]) => (
        <button
          key={name}
          type="button"
          role="radio"
          aria-checked={paper === v}
          className={v ? "paper" : "live"}
          title={`Значения для ${name}${now === v ? " — действуют сейчас" : ""}`}
          onClick={() => onChange(v)}
        >
          {icon}
          {name}
          {now === v && <i className="dot ok" aria-label="действует сейчас" />}
        </button>
      ))}
    </span>
  );
}
