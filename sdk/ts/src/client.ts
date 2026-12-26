import type {
  DecideRequest,
  Decision,
  EngineStats,
  OpeReport,
  OutcomeRequest,
} from "./types.ts";

export class BasalClient {
  private readonly baseUrl: string;

  constructor(baseUrl = "http://127.0.0.1:7979") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
  }

  async healthz(): Promise<boolean> {
    const res = await this.request<{ status: string }>("GET", "/healthz");
    return res.status === "ok";
  }

  async decide(req: DecideRequest): Promise<Decision> {
    return this.request<Decision>("POST", "/v1/decide", req);
  }

  async outcome(req: OutcomeRequest): Promise<boolean> {
    const res = await this.request<{ applied: boolean }>("POST", "/v1/outcome", req);
    return res.applied;
  }

  async bumpVersion(entityId: string): Promise<number> {
    const res = await this.request<{ entity_context_version: number }>(
      "POST",
      "/v1/bump-version",
      { entity_id: entityId },
    );
    return res.entity_context_version;
  }

  async auditOpe(): Promise<OpeReport> {
    return this.request<OpeReport>("GET", "/v1/ope");
  }

  async stats(): Promise<EngineStats> {
    return this.request<EngineStats>("GET", "/v1/stats");
  }

  private async request<T>(method: string, path: string, body?: unknown): Promise<T> {
    const init: RequestInit = {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    };
    const resp = await fetch(`${this.baseUrl}${path}`, init);
    const text = await resp.text();
    const parsed = text ? JSON.parse(text) : {};
    if (!resp.ok) {
      const msg = typeof parsed?.error === "string" ? parsed.error : text;
      throw new Error(`basal HTTP ${resp.status}: ${msg}`);
    }
    return parsed as T;
  }
}
