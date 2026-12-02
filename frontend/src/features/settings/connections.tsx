// Счёт: значок Paper/Live в шапке и переключатель в кабинете.

import { useState, type FormEvent } from "react";
import { CurrencyDollar, Flask } from "@phosphor-icons/react";


import { fmtN, plural } from "../../lib/format";

import { actions } from "../../store/actions";
import { useStore } from "../../store";
import { cfg } from "../bots";
import { IRow } from "../../components/irow";


/** Paper ↔ Live с защитой (ключ Bybit, PIN, подтверждение сервера). Живёт в кабинете → «Обзор». */
export function AccountSwitch({ openKey }: { openKey: (service: string) => void }) {
  const paper = useStore((s) => s.bot?.paper ?? true);
  const secrets = useStore((s) => s.secrets);
  const risk = useStore((s) => cfg(s.config, "RISK_PER_TRADE", 0.02));
  const slots = useStore((s) => cfg(s.config, "MAX_POSITIONS", 3));
  const liveShare = useStore((s) => cfg(s.config, "LIVE_CAPITAL_SHARE", 1));
  const balance = useStore((s) => s.balance);
  const [box, setBox] = useState(false);
  const [busy, setBusy] = useState(false);
  const bybitOk = !secrets || secrets.find((s) => s.service === "bybit")?.status === "ok";
  const pinSet = !secrets || Boolean(secrets.find((s) => s.service === "server")?.fields.find((f) => f.env === "TRADING_MODE_PIN")?.set);

  const goLive = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const pin = String(new FormData(e.currentTarget).get("pin") ?? "");
    setBusy(true);
    if (await actions.accountMode(false, pin)) setBox(false);
    setBusy(false);
  };
  const toPaper = async () => {
    setBusy(true);
    await actions.accountMode(true);
    setBusy(false);
  };

  return (
    <>
      <IRow
        icon={paper ? <Flask /> : <CurrencyDollar />}
        tone={paper ? "ok" : "bad"}
        title={paper ? "Paper — виртуальные сделки" : "Live — реальные деньги"}
        tip={
          paper
            ? "Деньги не тратятся. Переход на реальные деньги защищён PIN и подтверждением на сервере."
            : "Бот торгует реальными деньгами. Вернуться в Paper можно в любой момент: открытые позиции на бирже останутся, бот продолжит их сопровождать."
        }
        sub={paper ? "деньги не тратятся" : "бот торгует реальными деньгами"}
      >
        {paper ? (
          <button className="btn danger" type="button" onClick={() => setBox(!box)}>
            На Live…
          </button>
        ) : (
          <button className="btn" type="button" disabled={busy} onClick={() => void toPaper()}>
            В Paper
          </button>
        )}
      </IRow>
      {paper && box && (
        <div className="confirm-box">
          {!bybitOk ? (
            <>
              <b>Сначала подключите Bybit.</b>
              <span>Ключ Bybit не проверен — бот не сможет выставлять ордера.</span>
              <div className="btn-row">
                <button className="btn primary" type="button" onClick={() => openKey("bybit")}>
                  Открыть ключ Bybit
                </button>
                <button className="btn" type="button" onClick={() => setBox(false)}>
                  Отмена
                </button>
              </div>
            </>
          ) : !pinSet ? (
            <>
              <b>Сначала задайте PIN.</b>
              <span>Без PIN переход на реальные деньги невозможен. Задаётся кнопкой ниже.</span>
              <div className="btn-row">
                <button className="btn primary" type="button" onClick={() => openKey("server")}>
                  Задать PIN
                </button>
                <button className="btn" type="button" onClick={() => setBox(false)}>
                  Отмена
                </button>
              </div>
            </>
          ) : (
            <form onSubmit={goLive} style={{ display: "contents" }}>
              <b>Бот начнёт торговать реальными деньгами.</b>
              <span>
                До {slots} {plural(slots, ["сделки", "сделок", "сделок"])} сразу, {fmtN(risk * 100, 1)}% баланса на сделку (≈ ${fmtN(balance * risk * liveShare, 0)}).{" "}
                {liveShare < 1 ? `Бот распоряжается ${fmtN(liveShare * 100, 0)}% счёта.` : "Бот распоряжается всем счётом; начать с части можно в «Стратегия → Риск → Ручная настройка»."}{" "}
                Бэктест пока не нашёл у стратегий устойчивого преимущества.
              </span>
              <label className="kf">
                <span style={{ fontSize: 12, color: "var(--ink-2)" }}>PIN</span>
                <input className="inp" name="pin" type="password" inputMode="numeric" autoComplete="off" autoFocus />
              </label>
              <div className="btn-row">
                <button className="btn danger" type="submit" disabled={busy}>
                  Перейти на Live
                </button>
                <button className="btn" type="button" onClick={() => setBox(false)}>
                  Отмена
                </button>
              </div>
            </form>
          )}
        </div>
      )}
    </>
  );
}

/** Значок PAPER/LIVE в шапке: видно всегда; переключатель — в кабинете, куда он ведёт. */
export function AccountBadge() {
  const paper = useStore((s) => s.bot?.paper ?? true);
  const open = useStore((s) => s.openCabinet);
  return (
    <button
      type="button"
      className={`paper${paper ? "" : " live"}`}
      title={paper ? "Бумажная торговля: сделки виртуальные. Нажмите, чтобы открыть счёт" : "Реальная торговля на Bybit. Нажмите, чтобы открыть счёт"}
      onClick={() => open("main")}
    >
      {paper ? <Flask weight="bold" /> : <CurrencyDollar weight="bold" />}
      {paper ? "PAPER" : "LIVE"}
    </button>
  );
}
