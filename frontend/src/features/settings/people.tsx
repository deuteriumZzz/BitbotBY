// Кабинет → «Люди»: кому открыт вход. Видит и меняет только админ.

import { useEffect, useState, type FormEvent } from "react";
import { Crown, Link, User, UserPlus } from "@phosphor-icons/react";

import { EP } from "../../api/endpoints";
import { useArm } from "../../components/controls";
import { IRow } from "../../components/irow";
import { Q } from "../../components/tooltip";
import { api } from "../../lib/api";
import type { Person } from "../../lib/types";
import { useStore } from "../../store";

/** 1767000000 → «29 дек 2025». */
export const day = (ts: number): string => {
  const d = new Date(ts * 1000);
  const same = d.getFullYear() === new Date().getFullYear();
  return d.toLocaleDateString("ru-RU", { day: "numeric", month: "short", ...(same ? {} : { year: "numeric" }) }).replace(/\.?(\s*г\.)?$/, "");
};

/** Конец выбранного дня по времени этого компьютера; пусто — без срока. */
export const endOfDay = (value: string): number | null => (value ? Math.floor(new Date(`${value}T23:59:59`).getTime() / 1000) : null);

const iso = (ts: number): string => {
  const d = new Date(ts * 1000);
  return [d.getFullYear(), String(d.getMonth() + 1).padStart(2, "0"), String(d.getDate()).padStart(2, "0")].join("-");
};
const now = () => Date.now() / 1000;

/** Одна строка под именем: что с доступом прямо сейчас. */
export function status(p: Person): { text: string; tone?: "ok" | "warn" | "bad" } {
  const who = p.tg_username ? `@${p.tg_username}` : p.tg_name || "без ника";
  switch (p.state) {
    case "active":
      return { text: `${who} · ${p.until ? `до ${day(p.until)}` : "без срока"}${p.last_login ? ` · вход ${day(p.last_login)}` : " · входа ещё не было"}`, tone: "ok" };
    case "waiting":
      return { text: `Ссылку открыли: ${p.tg_name ? `${p.tg_name}, ` : ""}${p.tg_username ? `@${p.tg_username}` : "без ника"}. Ждали ${p.username ? `@${p.username}` : "без ника"}.`, tone: "warn" };
    case "invited":
      return { text: `${p.username ? `@${p.username} · ` : ""}ссылка ждёт до ${p.invite_until ? day(p.invite_until) : "завтра"}` };
    case "burned":
      return { text: "ссылка больше не действует", tone: "bad" };
    case "expired":
      return { text: `${who} · срок вышел${p.until ? ` ${day(p.until)}` : ""}`, tone: "bad" };
    default:
      return { text: `${who} · доступ закрыт`, tone: "bad" };
  }
}

function LinkBox({ link, name, close }: { link: string; name: string; close: () => void }) {
  const say = useStore.getState().say;
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link);
      say("Ссылка скопирована");
    } catch {
      say("Не скопировалось. Выделите ссылку вручную.");
    }
  };
  return (
    <div className="ppl-link" role="status">
      <p>
        Отправьте ссылку человеку «{name}». Она одноразовая, работает сутки и больше здесь не появится.
      </p>
      <input className="inp" readOnly value={link} aria-label="Ссылка-приглашение" onFocus={(e) => e.currentTarget.select()} />
      <div className="ppl-b">
        <button className="btn primary" type="button" onClick={() => void copy()}>
          Скопировать
        </button>
        <a className="btn" href={`https://t.me/share/url?url=${encodeURIComponent(link)}`} target="_blank" rel="noopener noreferrer">
          Отправить в Telegram
        </a>
        <button className="btn" type="button" onClick={close}>
          Готово
        </button>
      </div>
    </div>
  );
}

const Until = ({ value, onChange }: { value: string; onChange: (v: string) => void }) => (
  <label className="kf">
    <span className="kf-l">Доступ до (пусто — без срока)</span>
    <input className="inp" type="date" value={value} min={iso(now())} onChange={(e) => onChange(e.target.value)} />
  </label>
);

export function PeopleCard() {
  const data = useStore((s) => s.people);
  const load = useStore((s) => s.loadPeople);
  const act = useStore((s) => s.act);
  const [form, setForm] = useState(false);
  const [until, setUntil] = useState("");
  const [busy, setBusy] = useState(false);
  const [link, setLink] = useState<{ link: string; name: string } | null>(null);
  const [open, setOpen] = useState("");
  useEffect(() => {
    void load().catch(() => undefined);
  }, [load]);
  if (!data) return null;

  const run = async (fn: () => Promise<{ link?: string; person?: Person | null }>, ok?: string) => {
    setBusy(true);
    const done = await act(async () => {
      const r = await fn();
      if (r.link && r.person) setLink({ link: r.link, name: r.person.name });
      await load();
    }, ok);
    setBusy(false);
    return done;
  };
  const invite = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const f = new FormData(e.currentTarget);
    if (await run(() => api("POST", EP.people, { name: f.get("name"), username: f.get("username"), until: endOfDay(until) }))) {
      setForm(false);
      setUntil("");
    }
  };

  return (
    <article className="card ppl">
      <div className="card-h">
        <h2>Люди</h2>
        <Q tip="Регистрации нет: войти может только тот, кого вы пригласили. Приглашённый видит свой кабинет, ваш бот, сделки и ключи ему не видны. Человека бот узнаёт по постоянному номеру Telegram, смена ника ничего не меняет." />
        {!form && (
          <button
            className="btn ppl-add"
            type="button"
            disabled={!data.bot}
            onClick={() => {
              setForm(true);
              setLink(null);
            }}
          >
            <UserPlus aria-hidden="true" />
            Пригласить
          </button>
        )}
      </div>
      {!data.bot && <p className="note-soon">Приглашение — это ссылка на вашего Telegram-бота. Подключите его и перезапустите бота.</p>}
      {data.bot && !data.online && (
        <p className="note-soon">Пригласить можно уже сейчас, но кабинет откроется у человека, когда бот переедет на сервер с адресом: пока приложение видно только на этом компьютере.</p>
      )}
      {form && (
        <form className="ppl-f" onSubmit={(e) => void invite(e)}>
          <label className="kf">
            <span className="kf-l">Имя, как узнаете в списке</span>
            <input className="inp" name="name" required maxLength={64} autoFocus autoComplete="off" />
          </label>
          <label className="kf">
            <span className="kf-l">
              Ник в Telegram
              <Q tip="Ник совпадёт — доступ откроется сам. Не совпадёт или не указан — бот спросит вас, тот ли это человек." />
            </span>
            <input className="inp" name="username" placeholder="@ivan" maxLength={64} autoComplete="off" autoCapitalize="none" spellCheck={false} />
          </label>
          <Until value={until} onChange={setUntil} />
          <div className="ppl-b">
            <button className="btn primary" type="submit" disabled={busy}>
              Получить ссылку
            </button>
            <button className="btn" type="button" onClick={() => setForm(false)}>
              Отмена
            </button>
          </div>
        </form>
      )}
      {link && <LinkBox {...link} close={() => setLink(null)} />}
      <IRow icon={<Crown />} title="Вы" sub="админ: видите людей, приглашаете и закрываете доступ" />
      {data.people.map((p) => (
        <Row key={p.id} p={p} busy={busy} open={open === p.id} toggle={() => setOpen(open === p.id ? "" : p.id)} run={run} />
      ))}
    </article>
  );
}

type Run = (fn: () => Promise<{ link?: string; person?: Person | null }>, ok?: string) => Promise<boolean>;

function Row({ p, busy, open, toggle, run }: { p: Person; busy: boolean; open: boolean; toggle: () => void; run: Run }) {
  const st = status(p);
  const [until, setUntil] = useState(p.until ? iso(p.until) : "");
  const [delArmed, armDel] = useArm();
  const go = (action: string, ok: string) => void run(() => api("POST", EP.personAct(p.id, action)), ok);
  const changed = (p.until ? iso(p.until) : "") !== until;
  return (
    <div className="ppl-i">
      <IRow icon={p.state === "invited" ? <Link /> : <User />} title={p.name} sub={st.text} tone={st.tone}>
        {p.state === "waiting" ? (
          <>
            <button className="btn primary" type="button" disabled={busy} onClick={() => go("approve", `Доступ для «${p.name}» открыт`)}>
              Впустить
            </button>
            <button className="btn" type="button" disabled={busy} onClick={() => go("deny", "Отказано, ссылка погашена")}>
              Отказать
            </button>
          </>
        ) : (
          <button className="btn" type="button" aria-expanded={open} aria-label={`${open ? "Свернуть" : "Изменить"}: ${p.name}`} onClick={toggle}>
            {open ? "Свернуть" : "Изменить"}
          </button>
        )}
      </IRow>
      {open && p.state !== "waiting" && (
        <div className="ppl-e">
          <Until value={until} onChange={setUntil} />
          <div className="ppl-b">
            {changed && (
              <button className="btn primary" type="button" disabled={busy} onClick={() => void run(() => api("PATCH", EP.person(p.id), { until: endOfDay(until) }), "Срок изменён")}>
                Сохранить срок
              </button>
            )}
            {p.state === "active" && (
              <button className="btn" type="button" disabled={busy} onClick={() => go("block", `Доступ закрыт: ${p.name}`)}>
                Закрыть доступ
              </button>
            )}
            {p.state === "blocked" && p.tg_bound && (
              <button className="btn" type="button" disabled={busy} onClick={() => go("unblock", "Доступ снова открыт")}>
                Открыть доступ
              </button>
            )}
            {(p.state === "invited" || p.state === "burned" || (p.state === "blocked" && !p.tg_bound)) && (
              <button className="btn" type="button" disabled={busy} onClick={() => go("link", "Прежняя ссылка погашена")}>
                Новая ссылка
              </button>
            )}
            <button
              className={`btn danger${delArmed ? " armed" : ""}`}
              type="button"
              disabled={busy}
              onClick={() => armDel() && void run(() => api("DELETE", EP.person(p.id)), `Удалено из списка: ${p.name}`)}
            >
              {delArmed ? "Точно удалить?" : "Удалить"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
