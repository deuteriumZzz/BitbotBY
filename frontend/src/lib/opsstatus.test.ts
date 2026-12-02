import { describe, expect, it } from "vitest";
import { opsSummary, protectionLines } from "./format";
import type { OpsStatus } from "./types";

const base: OpsStatus = {
  mode: "paper", prompt_version: "v3", flags: { WS_SHADOW_ENABLED: true, AI_SANITIZE_PROMPT: false, UNKNOWN: true },
  forecaster: "none", ws: null, backup: null, emergency: 0, ts: "2026-11-24T10:00:00Z",
};

describe("opsSummary", () => {
  const get = (o: Partial<OpsStatus>, ai: boolean, key: string) => opsSummary({ ...base, ...o }, ai).lines.find((l) => l.key === key)!;
  it("показывает только известные флаги", () => {
    expect(opsSummary(base, true).lines.map((l) => [l.key, l.state])).toEqual([["WS_SHADOW_ENABLED", "watch"], ["AI_SANITIZE_PROMPT", "off"]]);
  });
  it("«работает» про AI — только когда AI есть", () => {
    const flags = { AI_STRICT_VALIDATION: true, DATA_QUALITY_GATE: true };
    expect(get({ flags }, false, "AI_STRICT_VALIDATION").text).toBe("ждёт AI");
    expect(get({ flags }, true, "AI_STRICT_VALIDATION").text).toBe("работает");
    expect(get({ flags }, false, "DATA_QUALITY_GATE").text).toBe("работает");
  });
  it("тревога при молчащих потоках и ошибке копии", () => {
    const o = { flags: { WS_SHADOW_ENABLED: true, DB_BACKUP_ENABLED: true }, ws: { streams: 4, silent: ["a"], reconnects: 0, lag_p99_ms: null, gaps: 0 }, backup: { ok: false, at: "", path: null, error: "диск" } };
    expect(get(o, true, "WS_SHADOW_ENABLED")).toMatchObject({ alarm: true, sub: "молчат 1 из 4 потоков" });
    expect(get(o, true, "DB_BACKUP_ENABLED")).toMatchObject({ alarm: true, sub: "копия не создана: диск" });
  });
  it("норма потока", () => {
    const o = { ws: { streams: 4, silent: [], reconnects: 1, lag_p99_ms: 120.4, gaps: 0 } };
    expect(get(o, true, "WS_SHADOW_ENABLED")).toMatchObject({ alarm: false, sub: "4 потока в норме, задержка до 120 мс" });
  });
});

describe("protectionLines", () => {
  it("статусы словами; технических флагов (в т. ч. теневой проверки риска) в списке нет", () => {
    const lines = protectionLines({
      ...base,
      flags: { MACRO_BLACKOUT_ENABLED: true, RISK_GATE_SHADOW: true, DATA_QUALITY_GATE: false, AI_STRICT_VALIDATION: true },
    });
    expect(lines.map((l) => [l.key, l.text])).toEqual([
      ["MACRO_BLACKOUT_ENABLED", "работает"],
      ["DATA_QUALITY_GATE", "выключено"],
    ]);
  });
});
