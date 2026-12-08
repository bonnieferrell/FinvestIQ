import { render, screen } from "@testing-library/react";
import { DataTable, ErrorMessage, StatTile } from "../components/ui";
import LoginPage from "../pages/LoginPage";
import { AuthProvider } from "../hooks/useAuth";
import userEvent from "@testing-library/user-event";

describe("ui components", () => {
  it("renders a stat tile with a signed change", () => {
    render(<StatTile label="Return" value="12.0%" change={0.0123} />);
    expect(screen.getByText("Return")).toBeInTheDocument();
    expect(screen.getByText("+1.23%")).toHaveClass("text-gain");
  });

  it("renders table rows and an empty state", () => {
    const { rerender } = render(<DataTable rows={[{ a: "x", b: 1 }]} columns={[{ key: "a", label: "A" }, { key: "b", label: "B", align: "right" }]} />);
    expect(screen.getByRole("columnheader", { name: "A" })).toBeInTheDocument();
    expect(screen.getByText("x")).toBeInTheDocument();
    rerender(<DataTable rows={[]} columns={[{ key: "a", label: "A" }]} empty="Nothing here" />);
    expect(screen.getByText("Nothing here")).toBeInTheDocument();
  });

  it("shows error messages as alerts", () => {
    render(<ErrorMessage error={{ message: "boom" }} />);
    expect(screen.getByRole("alert")).toHaveTextContent("boom");
  });
});

describe("login page", () => {
  it("toggles between sign in and registration", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(new Response("{}", { status: 401 }));
    render(<AuthProvider><LoginPage /></AuthProvider>);
    expect(screen.getByRole("form", { name: "Sign in" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: /create an account/i }));
    expect(screen.getByRole("form", { name: "Create account" })).toBeInTheDocument();
    expect(screen.getByLabelText(/full name/i)).toBeInTheDocument();
  });
});
