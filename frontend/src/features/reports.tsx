// Проверки (только чтение): разбор одного решения «данные → решение → исполнение → итог»
// и целостность базы сделок. Общий разбор — «Что с ботом» (diagnose.tsx).

import { useState } from "react";

import { api } from "../lib/api";
import { EP } from "../api/endpoints";

export function ReportsCard() {
  const [decision, setDecision] = useState("");
  const [text, setText] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  const run = async (path: string) => {
    setBusy(true);
    setErr("");
    try {
      setText((await api<{ text: string }>("GET", path)).text);
    } catch (e) {
      setText("");
      setErr(e instanceof Error ? e.message : "Не удалось построить отчёт.");
    } finally {
      setBusy(false);
    }
  };

  const id = decision.trim();
  return (
    <article className="card rep">
      <div className="card-h">
        <h2>Проверки</h2>
      </div>
      <button type="button" className="btn" disabled={busy} onClick={() => void run(EP.reportsDbcheck)}>
        Проверить базу
      </button>
      <form
        className="btn-row rep-audit"
        onSubmit={(e) => {
          e.preventDefault();
          if (id) void run(EP.reportsAudit(id));
        }}
      >
        <input className="inp" value={decision} onChange={(e) => setDecision(e.target.value)} placeholder="ID решения из журнала" aria-label="ID решения" />
        <button type="submit" className="btn" disabled={busy || !id}>
          Разобрать решение
        </button>
      </form>
      {err && <p className="err">{err}</p>}
      {text && <pre className="job-out">{text}</pre>}
    </article>
  );
}
