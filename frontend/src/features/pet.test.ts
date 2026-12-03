import { describe, expect, it } from "vitest";

import type { Season } from "../lib/types";
import { petState } from "./pet";

const season = (signal: Season["signal"]): Season => ({ signal, altcoin_index: 40, btc_dominance: 50, btc_30d: 1, checked_at: 0 });
const st = (signal: Season["signal"], over = {}) => petState({ profile: "altcoin", season: season(signal), auto: false, paused: false, ...over });

describe("сценка у кнопки: профиль и сезон", () => {
  it("тревожит, только когда сезон явный и чужой", () => {
    expect(st("altcoin")).toMatchObject({ miss: false, season: "Альтсезон" });
    expect(st("bluechip")).toMatchObject({ miss: true, season: "Сезон BTC" });
    expect(st("meme").season).toBe("Мем-сезон");
    expect(st(null)).toMatchObject({ miss: false, season: "Сезона нет" });
    expect(st(null, { season: null }).season).toBe("Сезон узнаём");
  });
  it("на паузе несовпадение тоже видно; про автосмену говорит по настройке", () => {
    expect(st("bluechip", { paused: true })).toMatchObject({ miss: true });
    expect(st("bluechip", { auto: true }).tip).toContain("сменит профиль сам");
    expect(st("bluechip").tip).toContain("менять его сам бот не будет");
  });
});
