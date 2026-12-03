// Поля настроек списком — числом или тумблером — для карточек, где у параметров свой дом
// («Как рискуем», «Сигналы для решения», «Каналы Telegram»). Отдельный модуль, чтобы
// bots.tsx и settings.tsx могли его брать без циклического импорта.

import type { SettingDef } from "../lib/types";
import { actions } from "../store/actions";
import { useStore } from "../store";
import { Toggle } from "../components/controls";
import { riskIcon } from "./riskIcons";

/** Значение так, как его вводят: проценты — в процентах. */
export const shown = (d: SettingDef, v: unknown) => (d.type === "pct" ? +(Number(v) * 100).toFixed(4) : v);
export const unitOf = (d: SettingDef) => (d.type === "pct" ? "%" : d.unit);

/** Числовое поле настройки; сохраняется по Enter или когда из него вышли: недописанное число не должно
 * сработать как порог. Вне границ или отказ сервера — возвращается прежнее значение. */
export function ParamInput({ d, label, id }: { d: SettingDef; label?: string; id?: string }) {
  const now = useStore((st) => st.config[d.key]?.value);
  const save = async (el: HTMLInputElement) => {
    const was = String(shown(d, now ?? d.default));
    const n = Number(el.value.replace(",", "."));
    const raw = d.type === "pct" ? +(n / 100).toFixed(6) : d.type === "int" ? Math.round(n) : n;
    if (el.value === was) return;
    const u = unitOf(d) ? ` ${unitOf(d)}` : "";
    if (!el.value.trim() || !Number.isFinite(n) || (d.min !== null && raw < d.min) || (d.max !== null && raw > d.max)) {
      el.value = was;
      useStore.getState().say(`${d.label}: от ${shown(d, d.min)} до ${shown(d, d.max)}${u}.`);
    } else if (raw === now) el.value = was;
    else if (!(await actions.patchConfig({ [d.key]: raw }))) el.value = was;
  };
  return (
    <span className="numf">
      <input
        key={String(now)}
        id={id}
        type="number"
        inputMode="decimal"
        aria-label={label}
        step={d.type === "pct" ? +((d.step ?? 0.0001) * 100).toFixed(4) : (d.step ?? (d.type === "int" ? 1 : 0.01))}
        min={d.min === null ? undefined : Number(shown(d, d.min))}
        max={d.max === null ? undefined : Number(shown(d, d.max))}
        defaultValue={String(shown(d, now ?? d.default))}
        disabled={d.readonly}
        onBlur={(e) => void save(e.currentTarget)}
        onKeyDown={(e) => e.key === "Enter" && e.currentTarget.blur()}
      />
      <span className="u">{unitOf(d)}</span>
    </span>
  );
}

/** Те, что применяются только после перезапуска бота, — со значком ↻. mark — «· сейчас» (значение текущего счёта). */
export function ParamList({ keys, mark = [] }: { keys: string[]; mark?: string[] }) {
  const config = useStore((s) => s.config);
  const schema = useStore((s) => s.schema);
  const defs = keys.map((k) => schema.find((d) => d.key === k)).filter((d): d is SettingDef => Boolean(d));
  return (
    <div className="tgch-params">
      {defs.map((d) => {
        const v = config[d.key]?.value ?? d.default;
        const label = (
          <span title={d.hint || undefined}>
            {riskIcon(d.key)}
            {d.label}
            {mark.includes(d.key) && " · сейчас"}
            {!d.hot && (
              <small className="prm-restart" title="Заработает после перезапуска бота" aria-label="после перезапуска">
                {" "}
                ↻
              </small>
            )}
          </span>
        );
        if (d.type === "bool")
          return (
            <div className="cool" key={d.key}>
              {label}
              <Toggle on={Boolean(v)} label={d.label} onChange={(on) => void actions.patchConfig({ [d.key]: on })} />
            </div>
          );
        return (
          <label className="cool" key={d.key}>
            {label}
            <ParamInput d={d} />
          </label>
        );
      })}
    </div>
  );
}
