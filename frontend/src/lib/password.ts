/**
 * Client-side mirror of the server's password policy, so people see what is missing while
 * typing. The server remains the authority and re-checks every rule.
 */

export interface PasswordCheck {
  label: string;
  ok: boolean;
}

const COMMON = ["password", "123456", "qwerty", "letmein", "welcome", "finvestiq"];

export function passwordChecks(password: string, userInputs: string[] = []): PasswordCheck[] {
  const lowered = password.toLowerCase();
  // Same rule as the server: the part of each input before "@", if 4+ characters, must not appear.
  const fragments = userInputs.map((v) => (v ?? "").split("@")[0].toLowerCase()).filter((t) => t.length >= 4);
  return [
    { label: "At least 12 characters", ok: password.length >= 12 },
    { label: "An uppercase letter", ok: /[A-Z]/.test(password) },
    { label: "A lowercase letter", ok: /[a-z]/.test(password) },
    { label: "A digit", ok: /\d/.test(password) },
    { label: "A symbol", ok: /[^A-Za-z0-9]/.test(password) },
    { label: "No part of your name or e-mail", ok: !fragments.some((f) => lowered.includes(f)) },
    { label: "No character repeated four times in a row", ok: !/(.)\1{3,}/.test(password) },
    { label: "No common password", ok: !COMMON.some((c) => lowered.includes(c)) },
  ];
}

export const passwordAcceptable = (password: string, userInputs: string[] = []) =>
  passwordChecks(password, userInputs).every((c) => c.ok);

/** Rough strength from length and character variety, for a meter (0 to 4). */
export function passwordStrength(password: string): 0 | 1 | 2 | 3 | 4 {
  if (!password) return 0;
  const classes = [/[a-z]/, /[A-Z]/, /\d/, /[^A-Za-z0-9]/].filter((r) => r.test(password)).length;
  const score = Math.min(4, Math.floor(password.length / 6) + classes - 2);
  return Math.max(0, score) as 0 | 1 | 2 | 3 | 4;
}
