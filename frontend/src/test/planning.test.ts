import { exitGrid, fanRows, parseAmount, parseBrackets, parseCsv, parseInvoicesCsv, parseTransactionsCsv, profitCurve, total } from "../lib/planning";

describe("CSV parsing", () => {
  it("handles quoted fields with commas", () => {
    const rows = parseCsv('date,description,amount\n2026-01-01,"ACME, INC PAYROLL",5000');
    expect(rows).toEqual([{ date: "2026-01-01", description: "ACME, INC PAYROLL", amount: "5000" }]);
  });

  it("parses money in common bank formats", () => {
    expect(parseAmount("1,234.50")).toBe(1234.5);
    expect(parseAmount("(45.00)")).toBe(-45);
    expect(parseAmount("-$12")).toBe(-12);
    expect(() => parseAmount("n/a")).toThrow();
  });

  it("accepts signed amounts or debit and credit columns", () => {
    expect(parseTransactionsCsv("date,description,amount\n2026-01-02,RENT,-1500")[0].amount).toBe(-1500);
    const split = parseTransactionsCsv("Date,Narrative,Debit,Credit\n2026-01-02,RENT,1500,\n2026-01-03,SALARY,,5000");
    expect(split.map((t) => t.amount)).toEqual([-1500, 5000]);
    expect(split[0].description).toBe("RENT");
  });

  it("requires a date", () => {
    expect(() => parseTransactionsCsv("description,amount\nRENT,-1")).toThrow(/missing date/);
  });

  it("parses invoices", () => {
    const rows = parseInvoicesCsv("invoice_id,counterparty,issue_date,due_date,amount,paid\nI1,Acme,2026-01-01,2026-01-31,\"1,200\",200");
    expect(rows[0]).toEqual({ invoice_id: "I1", counterparty: "Acme", issue_date: "2026-01-01", due_date: "2026-01-31", amount: 1200, paid: 200 });
    expect(() => parseInvoicesCsv("invoice_id,amount\nI1,5")).toThrow(/missing counterparty/);
  });
});

describe("tax brackets", () => {
  it("accepts decimals or percentages and sorts by lower bound", () => {
    expect(parseBrackets("11925, 12%\n0, 0.10\n# comment\n48475; 22%")).toEqual([[0, 0.1], [11925, 0.12], [48475, 0.22]]);
  });

  it("rejects invalid schedules", () => {
    expect(() => parseBrackets("100, 10%")).toThrow(/start at 0/);
    expect(() => parseBrackets("0, 150%")).toThrow(/between 0 and 100/);
    expect(() => parseBrackets("")).toThrow(/at least one/);
    expect(() => parseBrackets("0, abc")).toThrow(/bracket 1/);
  });
});

describe("chart helpers", () => {
  it("profit crosses zero at the break-even volume", () => {
    const curve = profitCurve(50, 30, 100_000, 10_000, 11);
    expect(curve[0]).toEqual({ x: 0, revenue: 0, totalCost: 100_000, profit: -100_000 });
    expect(curve[5]).toMatchObject({ x: 5000, profit: 0 });
    expect(curve[10].profit).toBe(100_000);
  });

  it("builds fan rows and exit grids", () => {
    expect(fanRows({ ages: [40, 41], p10: [1, 2], p50: [3, 4], p90: [5, 6] })).toEqual([
      { x: 40, band: [1, 5], median: 3 }, { x: 41, band: [2, 6], median: 4 },
    ]);
    expect(exitGrid(80, 4)).toEqual([20, 40, 60, 80]);
    expect(total({ a: 1, b: 2.5 })).toBe(3.5);
  });
});
