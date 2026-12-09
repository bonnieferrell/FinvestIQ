import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { passwordAcceptable, passwordChecks, passwordStrength } from "../lib/password";

describe("password policy mirror", () => {
  it("accepts a password that satisfies every server rule", () => {
    expect(passwordAcceptable("Correct-Horse-Battery-9", ["ana@example.com", "Ana Analyst"])).toBe(true);
  });

  it("reports each missing rule", () => {
    const failed = passwordChecks("short", []).filter((c) => !c.ok).map((c) => c.label);
    expect(failed).toEqual(["At least 12 characters", "An uppercase letter", "A digit", "A symbol"]);
  });

  it("rejects names, e-mail fragments, repeats and common passwords", () => {
    const failing = (pw: string, inputs: string[] = []) => passwordChecks(pw, inputs).filter((c) => !c.ok).map((c) => c.label);
    expect(failing("Wanjiku-Secure-2026!", ["wanjiku@example.com"])).toEqual(["No part of your name or e-mail"]);
    expect(failing("Analyst-Secure-2026!", ["Ana Analyst"])).toEqual([]);
    expect(failing("Aaaaa-Bcdefg-123", [])).toEqual(["No character repeated four times in a row"]);
    expect(failing("MyPassword-2026!", [])).toEqual(["No common password"]);
  });

  it("scores strength from length and variety", () => {
    expect(passwordStrength("")).toBe(0);
    expect(passwordStrength("abc")).toBe(0);
    expect(passwordStrength("abcdefABCDEF")).toBe(2);
    expect(passwordStrength("Correct-Horse-Battery-9")).toBe(4);
  });
});

describe("SettingsPage", () => {
  it("only enables the change button once the new password is valid and confirmed", async () => {
    vi.resetModules();
    vi.doMock("../hooks/useAuth", () => ({
      useAuth: () => ({ user: { id: "u1", email: "ana@example.com", full_name: "Ana Analyst", role: "analyst", organization_id: null },
        refresh: async () => undefined }),
    }));
    const { default: SettingsPage } = await import("../pages/SettingsPage");
    render(<SettingsPage />);
    const button = screen.getByRole("button", { name: "Change password" });
    expect(button).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Current password"), "Old-Password-1!");
    await userEvent.type(screen.getByLabelText("New password"), "Correct-Horse-Battery-9");
    expect(button).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Confirm new password"), "Correct-Horse-Battery-9");
    expect(button).toBeEnabled();
    expect(screen.getByText(/Strong/)).toBeInTheDocument();
    vi.doUnmock("../hooks/useAuth");
  });
});
