// Telegram как источник сигналов: вход в аккаунт и каналы. Что именно присылать — в кабинете.
// В «Профи» — панель блока «Telegram» на схеме, в «Простом» — карточки в Настройках.

import { useStore } from "../../store";

import { NotifyRow } from "./alerts";
import { KeyLine } from "./keys";
import { TgChannelsCard } from "./telegram";

export function TelegramPanel() {
  const open = useStore((s) => s.openCabinet);
  return (
    <>
      <article className="card">
        <NotifyRow>
          <button className="btn" type="button" onClick={() => open("alerts")}>
            Какие
          </button>
        </NotifyRow>
        <KeyLine service="telethon" label="Вход в Telegram для чтения каналов" />
      </article>
      <TgChannelsCard />
    </>
  );
}
