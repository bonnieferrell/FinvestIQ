import { parseHoldings, portfolioValue } from "../pages/PortfoliosPage";
import { rebaseCurves } from "../pages/PortfolioPage";
import { growthPath } from "../pages/ValuationPage";
import { parseSymbols } from "../pages/OptimizerPage";
import { lastN } from "../pages/QuantPage";
import { formatUptime } from "../pages/AdminPage";
import type { Portfolio } from "../api/types";

describe("portfolio input parsing", () => {
  it("parses comma or space separated holdings and skips comments", () => {
    const rows = parseHoldings("# symbol qty price\naapl, 10, 190, 150, Technology\nJPM 5 200");
    expect(rows).toHaveLength(2);
    expect(rows[0]).toMatchObject({ symbol: "AAPL", quantity: 10, price: 190, cost_basis: 150, sector: "Technology", asset_class: "equity" });
    expect(rows[1]).toMatchObject({ symbol: "JPM", cost_basis: null, sector: "unclassified" });
  });

  it("rejects rows without a positive price", () => {
    expect(() => parseHoldings("AAPL, 10")).toThrow(/line 1/);
    expect(() => parseHoldings("AAPL, 10, 0")).toThrow(/line 1/);
  });

  it("values a portfolio including cash", () => {
    const p = { cash: 100, holdings: [{ quantity: 2, price: 50 }, { quantity: 1, price: 25 }] } as unknown as Portfolio;
    expect(portfolioValue(p)).toBe(225);
  });
});

describe("analytics helpers", () => {
  it("rebases curves to start at one", () => {
    const rows = rebaseCurves(["d1", "d2"], [200, 220], [50, 45]);
    expect(rows[0]).toEqual({ x: "d1", portfolio: 1, benchmark: 1 });
    expect(rows[1].portfolio).toBeCloseTo(1.1);
    expect(rows[1].benchmark).toBeCloseTo(0.9);
  });

  it("interpolates a linear growth fade", () => {
    expect(growthPath(0.1, 0.02, 5).map((g) => +g.toFixed(3))).toEqual([0.1, 0.08, 0.06, 0.04, 0.02]);
    expect(growthPath(0.05, 0.01, 1)).toEqual([0.05]);
  });

  it("normalises and de-duplicates symbol lists", () => {
    expect(parseSymbols(" aapl, MSFT;msft\tjpm ")).toEqual(["AAPL", "MSFT", "JPM"]);
  });

  it("takes the trailing window", () => {
    expect(lastN([1, 2, 3, 4], 2)).toEqual([3, 4]);
    expect(lastN([1], 5)).toEqual([1]);
  });

  it("formats uptime compactly", () => {
    expect(formatUptime(90)).toBe("1m");
    expect(formatUptime(3 * 3600 + 120)).toBe("3h 2m");
    expect(formatUptime(2 * 86400 + 3600)).toBe("2d 1h");
  });
});
