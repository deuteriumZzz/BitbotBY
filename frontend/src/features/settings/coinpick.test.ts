import { describe, expect, it } from "vitest";

import { readDraft } from "./coinpick";

const d = { n: "20", min_volume: "0,5", max_volume: "", min_range: "", max_range: "15" };

describe("отбор монет: черновик", () => {
  it("миллионы и запятая", () => expect(readDraft(d)).toEqual({ n: 20, min_volume: 500_000, max_volume: 0, min_range: 0, max_range: 15 }));
  it.each([
    [{ n: "" }, "от 1 до 200"],
    [{ n: "2,5" }, "от 1 до 200"],
    [{ min_volume: "abc" }, "числа"],
    [{ max_volume: "0,4" }, "Оборот"],
    [{ min_range: "15" }, "Движение"],
  ])("%o — понятная ошибка", (bad, word) => expect(readDraft({ ...d, ...bad })).toContain(word));
});
