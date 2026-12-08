import { api, tokenStore } from "../api/client";

function jsonResponse(status: number, body: unknown) {
  return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

describe("api client", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    tokenStore.set(null);
  });

  it("sends the bearer token", async () => {
    tokenStore.set({ access_token: "a1", refresh_token: "r1", expires_in: 900 });
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(200, { ok: true }));
    await expect(api("/thing")).resolves.toEqual({ ok: true });
    const headers = fetchMock.mock.calls[0][1]!.headers as Headers;
    expect(headers.get("Authorization")).toBe("Bearer a1");
  });

  it("refreshes once on 401 and retries", async () => {
    tokenStore.set({ access_token: "old", refresh_token: "r1", expires_in: 900 });
    const fetchMock = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse(401, { code: "unauthorized", message: "expired" }))
      .mockResolvedValueOnce(jsonResponse(200, { access_token: "new", refresh_token: "r2", expires_in: 900 }))
      .mockResolvedValueOnce(jsonResponse(200, { value: 42 }));
    await expect(api("/thing")).resolves.toEqual({ value: 42 });
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(tokenStore.get()?.access_token).toBe("new");
  });

  it("surfaces structured API errors", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse(422, { code: "validation_error", message: "bad input", details: { missing: ["x"] } }));
    await expect(api("/thing")).rejects.toMatchObject({ status: 422, code: "validation_error", message: "bad input" });
  });

  it("clears tokens when refresh fails", async () => {
    tokenStore.set({ access_token: "old", refresh_token: "bad", expires_in: 900 });
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse(401, { code: "unauthorized", message: "expired" }))
      .mockResolvedValueOnce(jsonResponse(401, { code: "unauthorized", message: "invalid refresh" }));
    await expect(api("/thing")).rejects.toMatchObject({ status: 401 });
    expect(tokenStore.get()).toBeNull();
  });
});
