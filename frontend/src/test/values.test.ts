import { buildPayload, curlSnippet, formatScalar, humanise, isNumberArray, isTable, missingRequired, parseFieldValue, tableColumns } from "../lib/values";

describe("parseFieldValue", () => {
  it("recognises numbers, percentages, booleans and null", () => {
    expect(parseFieldValue("42")).toBe(42);
    expect(parseFieldValue("-0.5")).toBe(-0.5);
    expect(parseFieldValue("1_000_000")).toBe(1_000_000);
    expect(parseFieldValue("1e-3")).toBe(0.001);
    expect(parseFieldValue("5%")).toBeCloseTo(0.05);
    expect(parseFieldValue("true")).toBe(true);
    expect(parseFieldValue("null")).toBeNull();
  });

  it("parses JSON objects and arrays and comma lists", () => {
    expect(parseFieldValue('{"a": [1, 2]}')).toEqual({ a: [1, 2] });
    expect(parseFieldValue("[1, 2, 3]")).toEqual([1, 2, 3]);
    expect(parseFieldValue("0.1, 0.2, -0.3")).toEqual([0.1, 0.2, -0.3]);
  });

  it("keeps plain text and treats blanks as missing", () => {
    expect(parseFieldValue("AAPL")).toBe("AAPL");
    expect(parseFieldValue("2026-12-09")).toBe("2026-12-09");
    expect(parseFieldValue("   ")).toBeUndefined();
  });

  it("reports malformed JSON", () => {
    expect(() => parseFieldValue("{oops")).toThrow(/invalid JSON/);
  });
});

describe("payload helpers", () => {
  it("drops empty fields and lists missing required ones", () => {
    const fields = { price: "50", variable_cost: "", fixed_costs: "1000" };
    expect(buildPayload(fields)).toEqual({ price: 50, fixed_costs: 1000 });
    expect(missingRequired(["price", "variable_cost", "fixed_costs"], fields)).toEqual(["variable_cost"]);
  });

  it("produces a shell-safe curl command", () => {
    const cmd = curlSnippet("ai.query", { question: "what's up" });
    expect(cmd).toContain("/operations/ai.query");
    expect(cmd).toContain(`what'\\''s up`);
  });
});

describe("result shape detection and formatting", () => {
  it("detects tables and number series", () => {
    expect(isTable([{ a: 1 }, { a: 2, b: 3 }])).toBe(true);
    expect(isTable([])).toBe(false);
    expect(isTable([1, 2])).toBe(false);
    expect(isNumberArray([1, 2, 3])).toBe(true);
    expect(isNumberArray([1])).toBe(false);
    expect(tableColumns([{ a: 1 }, { b: 2, a: 3 }])).toEqual(["a", "b"]);
  });

  it("formats by key", () => {
    expect(humanise("expected_credit_loss")).toBe("Expected credit loss");
    expect(formatScalar("sharpe_ratio", 1.2345)).toBe("1.23");
    expect(formatScalar("success_probability", 0.8512)).toBe("85.12%");
    expect(formatScalar("growth", 12)).toBe("12");
    expect(formatScalar("mrr_growth", 0.05)).toBe("5.00%");
    expect(formatScalar("total", 1500000)).toBe("1,500,000");
    expect(formatScalar("anything", true)).toBe("yes");
    expect(formatScalar("x", null)).toBe("n/a");
    expect(formatScalar("x", Infinity)).toBe("∞");
  });
});
