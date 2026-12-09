import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import WorkspacePage from "../pages/WorkspacePage";
import { describeAlert, parseSymbolList, rsiZone, timeAgo, validateCron } from "../lib/workspace";

describe("workspace helpers", () => {
  it("describes alert rules in plain English", () => {
    expect(describeAlert({ symbol: "AAPL", metric: "rsi_14", operator: "<", threshold: 30 })).toBe("AAPL RSI 14 falls below 30");
    expect(describeAlert({ symbol: "SPY", metric: "price", operator: "crosses_above", threshold: 600 })).toBe("SPY price crosses above 600");
    expect(describeAlert({ symbol: "X", metric: "sma_50", operator: "weird", threshold: 1 })).toBe("X SMA 50 weird 1");
  });

  it("parses, normalises and de-duplicates ticker lists", () => {
    expect(parseSymbolList("aapl msft, AAPL;brk.b  eurusd=x")).toEqual({ symbols: ["AAPL", "MSFT", "BRK.B", "EURUSD=X"], invalid: [] });
    expect(parseSymbolList("ok $$$ also_bad").invalid).toEqual(["$$$", "ALSO_BAD"]);
  });

  it("validates cron expressions", () => {
    expect(validateCron("0 7 * * 1-5")).toBeNull();
    expect(validateCron("*/15 9-17 * * 1,3,5")).toBeNull();
    expect(validateCron("0 7 * *")).toMatch(/five fields/);
    expect(validateCron("60 7 * * *")).toMatch(/field 1/);
    expect(validateCron("0 7 * * 5-1")).toMatch(/reversed/);
    expect(validateCron("0 7 * * */x")).toMatch(/invalid step/);
  });

  it("classifies RSI zones and relative times", () => {
    expect([rsiZone(75), rsiZone(25), rsiZone(50), rsiZone(undefined)]).toEqual(["overbought", "oversold", "neutral", "unknown"]);
    const now = new Date("2026-12-09T12:00:00Z");
    expect(timeAgo("2026-12-09T11:59:40Z", now)).toBe("just now");
    expect(timeAgo("2026-12-09T11:45:00Z", now)).toBe("15 min ago");
    expect(timeAgo("2026-12-09T07:00:00Z", now)).toBe("5 h ago");
    expect(timeAgo("2026-12-06T12:00:00Z", now)).toBe("3 d ago");
  });
});

describe("WorkspacePage", () => {
  it("lists watchlists from the API and rejects invalid tickers before saving", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const url = String(input);
      const body = url.endsWith("/watchlists")
        ? [{ id: "w1", name: "Tech", symbols: ["AAPL", "MSFT"], created_at: "2026-12-01T00:00:00Z" }]
        : [{ symbol: "AAPL", price: 190.5, change_1d: 0.01, change_1m: 0.05, rsi_14: 72, trend: "uptrend", signals: ["RSI overbought"] }];
      return new Response(JSON.stringify(body), { status: 200, headers: { "content-type": "application/json" } });
    });
    render(<QueryClientProvider client={new QueryClient()}><WorkspacePage /></QueryClientProvider>);
    expect(await screen.findByText("Tech")).toBeInTheDocument();
    expect(await screen.findByText("uptrend")).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Watchlist name"), "Bad");
    await userEvent.clear(screen.getByLabelText("Watchlist symbols"));
    await userEvent.type(screen.getByLabelText("Watchlist symbols"), "AAPL $$$");
    await userEvent.click(screen.getByRole("button", { name: "Create" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Not valid tickers: $$$");
    expect(fetchMock.mock.calls.some(([, init]) => init?.method === "POST")).toBe(false);
    fetchMock.mockRestore();
  });
});
