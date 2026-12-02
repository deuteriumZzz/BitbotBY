import { describe, expect, it } from "vitest";

import type { Person } from "../../lib/types";
import { endOfDay, status } from "./people";

const p = (over: Partial<Person>): Person => ({
  id: "1", name: "Иван", username: "ivan", state: "active", until: null, invite_until: null,
  tg_bound: true, tg_name: "Иван", tg_username: "ivan", asked: null, last_login: null, ...over,
});

describe("люди", () => {
  it("конец выбранного дня, пусто — без срока", () => {
    expect(endOfDay("")).toBeNull();
    const d = new Date((endOfDay("2027-01-05") ?? 0) * 1000);
    expect([d.getFullYear(), d.getMonth(), d.getDate(), d.getHours()]).toEqual([2027, 0, 5, 23]);
  });
  it("показывает, чем пришедший отличается от приглашённого", () => {
    const t = status(p({ state: "waiting", tg_username: "eve", tg_name: "Ева" })).text;
    expect(t).toContain("Ева, @eve");
    expect(t).toContain("Ждали @ivan");
    expect(status(p({ state: "waiting", tg_username: "", username: "" })).text).toContain("без ника");
  });
});
