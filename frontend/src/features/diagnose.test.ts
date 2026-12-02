import { describe, expect, it } from "vitest";

import { words } from "./diagnose";

describe("разбор: коды — словами приложения", () => {
  it("выход из сделки и статус AI", () => {
    expect(words("выходы «{exit:sl}», {ai:rate_limit} — 3")).toBe("выходы «по стоп-лоссу», лимит — 3");
    expect(words("«{exit:}» и {ai:новое}")).toBe("«без причины» и новое");
  });
});
