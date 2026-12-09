import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type { ReactNode } from "react";
import ResultView from "../components/ResultView";
import Tabs from "../components/Tabs";
import OperationForm from "../components/OperationForm";
import { groupOperations } from "../pages/ExplorerPage";
import type { OperationSpec } from "../api/types";

const spec = (name: string, category: string, description = ""): OperationSpec =>
  ({ name, category, description, permission: "analytics:run", required: [], optional: [], heavy: false });

function withClient(children: ReactNode) {
  return <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>;
}

describe("ResultView", () => {
  it("renders scalars, tables and nested sections", () => {
    render(<ResultView value={{ net_worth: 125000, verdict: "on track", lines: [{ category: "food", share: 0.2 }], detail: { irr: 0.11 } }} />);
    expect(screen.getByText("Net worth")).toBeInTheDocument();
    expect(screen.getByText("125,000")).toBeInTheDocument();
    expect(screen.getByText("on track")).toBeInTheDocument();
    expect(screen.getByRole("columnheader", { name: "Category" })).toBeInTheDocument();
    expect(screen.getByText("20.00%")).toBeInTheDocument();
    expect(screen.getByText("Detail")).toBeInTheDocument();
  });

  it("shows string lists as bullet points", () => {
    render(<ResultView value={["first finding", "second finding"]} />);
    expect(screen.getAllByRole("listitem")).toHaveLength(2);
  });
});

describe("Tabs", () => {
  it("switches panels", async () => {
    let active = "a";
    const { rerender } = render(<Tabs active={active} onChange={(id) => { active = id; }}
      tabs={[{ id: "a", label: "Alpha", render: () => <p>panel a</p> }, { id: "b", label: "Beta", render: () => <p>panel b</p> }]} />);
    expect(screen.getByText("panel a")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Beta" }));
    rerender(<Tabs active={active} onChange={() => undefined}
      tabs={[{ id: "a", label: "Alpha", render: () => <p>panel a</p> }, { id: "b", label: "Beta", render: () => <p>panel b</p> }]} />);
    expect(screen.getByText("panel b")).toBeInTheDocument();
  });
});

describe("explorer", () => {
  it("groups by category in a fixed order and filters by text", () => {
    const specs = [spec("risk.var", "risk", "Value at risk"), spec("valuation.dcf", "valuation", "Discounted cash flow"),
      spec("risk.stress", "risk", "Stress scenarios")];
    expect(groupOperations(specs, "").map(([c, list]) => [c, list.map((s) => s.name)])).toEqual([
      ["valuation", ["valuation.dcf"]], ["risk", ["risk.stress", "risk.var"]],
    ]);
    expect(groupOperations(specs, "cash").map(([c]) => c)).toEqual(["valuation"]);
    expect(groupOperations(specs, "nothing")).toEqual([]);
  });

  it("generated form validates required fields before calling the API", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");
    render(withClient(<OperationForm spec={{ ...spec("corporate.cvp", "corporate", "Break-even"), required: ["price", "fixed_costs"], optional: ["volume"] }} />));
    await userEvent.click(screen.getByRole("button", { name: "Run" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Fill in: Price, Fixed costs");
    expect(fetchMock).not.toHaveBeenCalled();
    fetchMock.mockRestore();
  });
});
