// Дверь приложения: вход по приглашению.

import { useEffect, useState, type FormEvent } from "react";
import { TelegramLogo } from "@phosphor-icons/react";

import { EP } from "../api/endpoints";
import { Icon } from "../components/icon";
import { api, ApiError } from "../lib/api";
import * as platform from "../lib/platform";
import type { Signin } from "../lib/types";
import { useStore } from "../store";

const CHECK_MS = 2000;

const Head = () => (
  <h1>
    {Icon.logo}
    BitbotBY
  </h1>
);

export function Login() {
  // Бот не отвечает — владелец может войти кодом: его шлёт сама панель.
  const [byCode, setByCode] = useState(false);
  const [server, setServer] = useState(platform.apiBase());
  const error = useStore((s) => s.loginError);
  if (platform.kind === "miniapp")
    return (
      <div className="login">
        <div className="card">
          <Head />
          <p>{error ?? "Не удалось войти. Закройте приложение и откройте его заново из бота."}</p>
        </div>
      </div>
    );
  return (
    <div className="login">
      <div className="card">
        <Head />
        {platform.kind === "desktop" && (
          <label className="kf">
            <span className="kf-l">Адрес сервера бота</span>
            <input
              className="inp"
              value={server}
              onChange={(e) => {
                setServer(e.target.value);
                platform.setApiBase(e.target.value.trim());
              }}
              placeholder="https://мой-сервер:8080"
            />
          </label>
        )}
        {byCode ? <ByCode /> : <ByNumber />}
        <button className="lnk" type="button" onClick={() => setByCode(!byCode)}>
          {byCode ? "Войти по числу" : "Бот не отвечает? Код владельцу"}
        </button>
      </div>
    </div>
  );
}

/** Число на экране выбирают в Telegram: так чужая ссылка входа никого не впустит. */
function ByNumber() {
  const enter = useStore((s) => s.enter);
  const [req, setReq] = useState<Signin | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const start = async () => {
    setBusy(true);
    setError("");
    try {
      setReq(await api<Signin>("POST", EP.authSignin));
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Не получилось начать вход.");
    }
    setBusy(false);
  };
  useEffect(() => {
    if (!req) return;
    let timer: ReturnType<typeof setTimeout>;
    let gone = false;
    const check = async () => {
      try {
        const r = await api<{ token?: string }>("POST", EP.authSigninCheck, { code: req.code, secret: req.secret });
        if (gone) return;
        if (r.token) return void enter(r.token);
      } catch (e) {
        if (gone) return;
        // Связь пропала на секунду — вход ещё жив; отказ сервера — конец попытки.
        if (e instanceof ApiError && e.status !== 0) {
          setError(e.message);
          setReq(null);
          return;
        }
      }
      timer = setTimeout(() => void check(), CHECK_MS);
    };
    timer = setTimeout(() => void check(), CHECK_MS);
    return () => {
      gone = true;
      clearTimeout(timer);
    };
  }, [req, enter]);
  if (!req)
    return (
      <>
        <p>Вход только по приглашению.</p>
        {error && (
          <p className="login-err" role="alert">
            {error}
          </p>
        )}
        <button className="btn primary" type="button" disabled={busy} onClick={() => void start()}>
          <TelegramLogo weight="fill" aria-hidden="true" />
          Войти через Telegram
        </button>
      </>
    );
  return (
    <>
      <p>Откройте бота и нажмите в нём это число:</p>
      <output className="login-n num" aria-label={`Число для входа: ${req.number}`}>
        {req.number}
      </output>
      <a className="btn primary" href={req.url} target="_blank" rel="noopener noreferrer">
        <TelegramLogo weight="fill" aria-hidden="true" />
        Открыть Telegram
      </a>
      <p className="login-wait" role="status">
        Жду ответа, у вас 3 минуты
      </p>
    </>
  );
}

function ByCode() {
  const requestCode = useStore((s) => s.requestCode);
  const verifyCode = useStore((s) => s.verifyCode);
  const [sent, setSent] = useState(false);
  const [busy, setBusy] = useState(false);
  const request = async () => {
    setBusy(true);
    setSent(await requestCode());
    setBusy(false);
  };
  const verify = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const code = String(new FormData(e.currentTarget).get("code") ?? "").replace(/\D/g, "");
    setBusy(true);
    await verifyCode(code);
    setBusy(false);
  };
  if (!sent)
    return (
      <>
        <p>6-значный код придёт владельцу бота в Telegram.</p>
        <button className="btn primary" type="button" disabled={busy} onClick={() => void request()}>
          Прислать код
        </button>
      </>
    );
  return (
    <form onSubmit={verify} style={{ display: "contents" }}>
      <p>Код отправлен в Telegram. Он действует 5 минут.</p>
      <input className="inp code" name="code" inputMode="numeric" autoComplete="one-time-code" maxLength={6} autoFocus aria-label="Код из Telegram" />
      <button className="btn primary" type="submit" disabled={busy}>
        Войти
      </button>
      <button className="btn" type="button" disabled={busy} onClick={() => setSent(false)}>
        Отправить код ещё раз
      </button>
    </form>
  );
}
