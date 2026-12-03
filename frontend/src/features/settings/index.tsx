// Вкладка «Настройки»: защита, компьютер, история со сбросом и поиск параметров. Счёт, ключ биржи, уведомления
// и люди — в кабинете. Всё про поведение бота —
// в блоках вкладки «Стратегия»; параметры целиком — поиском (Ctrl/⌘ K).

import { useEffect, useState } from "react";

import { type SettingsPane } from "../../lib/where";

import { MagnifyingGlass } from "@phosphor-icons/react";

import { More } from "../../components/more";
import { useStore } from "../../store";
import { plural } from "../../lib/format";
import { OpsCard } from "../bots";

import { ComputerCard } from "./computer";
import { Keys } from "./keys";
import { TelegramPanel } from "./tgpanel";
import { AllParams } from "./params";
import { HistoryCard } from "./tools";

export type Pane = SettingsPane;

const goTo = (pane: Pane | "map") => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  document.getElementById(`set-${pane}`)?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
};

export function Settings() {
  const simple = useStore((s) => s.ui === "simple");
  const jump = useStore((s) => s.paramSearch);
  const total = useStore((s) => s.schema.length);
  // Все параметры — в плашке внизу: раскрывают её, Ctrl/⌘ K или переход из другой вкладки.
  const [params, setParams] = useState(false);
  const [built, setBuilt] = useState(false);
  useEffect(() => {
    if (params) setBuilt(true);
  }, [params]);
  useEffect(() => {
    if (jump === null) return;
    setParams(true);
    setTimeout(() => goTo("all"), 0);
  }, [jump]);
  // Ключ, открытый в боковой панели (с карты или переходом из другой вкладки).
  const [key, setKey] = useState<string | null>(null);
  const keyJump = useStore((s) => s.keyJump);
  useEffect(() => {
    if (!keyJump) return;
    setKey(keyJump);
    useStore.setState({ keyJump: null });
  }, [keyJump]);
  return (
    <section className="view enter set-page" aria-label="Настройки">
      <Keys open={key} setOpen={setKey} only={[]} />
      <div className="cols">
        {/* В «Профи» Telegram — блок на схеме; в «Простом» схемы нет, поэтому здесь. */}
        {simple ? (
          <>
            <div className="col">
              <TelegramPanel />
            </div>
            <div className="col">
              <ComputerCard />
              <HistoryCard />
            </div>
          </>
        ) : (
          <>
            <div className="col" id="set-acct">
              <OpsCard />
            </div>
            <div className="col">
              <ComputerCard />
              <HistoryCard />
            </div>
          </>
        )}
      </div>
      {!simple && (
        <div id="set-all" className="set-params">
          <More icon={<MagnifyingGlass weight="bold" />} title="Найти параметр" sub={`${total} ${plural(total, ["настройка", "настройки", "настроек"])} бота, поиск по названию`} open={params} onToggle={() => setParams(!params)}>
            {built && <AllParams go={goTo} />}
          </More>
        </div>
      )}
    </section>
  );
}
