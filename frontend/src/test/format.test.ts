import { changeClass, formatMoney, formatNumber, formatPercent, toSeries } from "../lib/format";

describe("format helpers", () => {
  it("formats numbers with fixed digits and handles missing values", () => {
    expect(formatNumber(1234.567)).toBe("1,234.57");
    expect(formatNumber(2, 0)).toBe("2");
    expect(formatNumber(null)).toBe("n/a");
    expect(formatNumber(Number.NaN)).toBe("n/a");
  });

  it("formats percentages, optionally signed", () => {
    expect(formatPercent(0.1234)).toBe("12.3%");
    expect(formatPercent(0.05, 2, true)).toBe("+5.00%");
    expect(formatPercent(-0.05, 2, true)).toBe("-5.00%");
    expect(formatPercent(undefined)).toBe("n/a");
  });

  it("formats money in standard and compact notation", () => {
    expect(formatMoney(1500)).toBe("$1,500.00");
    expect(formatMoney(4_200_000_000, "USD", true)).toBe("$4.2B");
  });

  it("picks gain and loss colours", () => {
    expect(changeClass(0.1)).toBe("text-gain");
    expect(changeClass(-0.1)).toBe("text-loss");
    expect(changeClass(0)).toBe("text-ink-600");
  });

  it("zips x and y into chart rows", () => {
    expect(toSeries(["a", "b"], [1, null])).toEqual([{ x: "a", value: 1 }, { x: "b", value: null }]);
  });
});
