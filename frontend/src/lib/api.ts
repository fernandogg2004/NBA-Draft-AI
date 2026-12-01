/**
 * Typed client for the FastAPI service. In dev, Vite proxies /api to uvicorn (vite.config.ts);
 * in production the API serves the built app from the same origin. Override with VITE_API_BASE.
 */
import type {
  Meta,
  MockResult,
  MockStrategy,
  ModelReport,
  ProspectDetail,
  ProspectPage,
  TeamBoard,
  TeamDetail,
  TeamSummary,
} from "./types";

const BASE = (import.meta.env.VITE_API_BASE ?? "/api").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function get<T>(path: string, params?: Record<string, string | number | boolean | undefined>) {
  const qs = new URLSearchParams();
  Object.entries(params ?? {}).forEach(([k, v]) => {
    if (v !== undefined && v !== "") qs.set(k, String(v));
  });
  const url = `${BASE}${path}${qs.size ? `?${qs}` : ""}`;
  const res = await fetch(url);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : res.statusText;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export interface BoardQuery {
  limit?: number;
  offset?: number;
  q?: string;
  position?: string;
  conference?: string;
  max_class_year?: number;
  sort?: "ev" | "market" | "name";
}

export const api = {
  meta: () => get<Meta>("/meta"),
  model: () => get<ModelReport>("/model"),
  prospects: (q: BoardQuery) => get<ProspectPage>("/prospects", { ...q }),
  prospect: (id: number) => get<ProspectDetail>(`/prospects/${id}`),
  teams: () => get<TeamSummary[]>("/teams"),
  team: (abbr: string) => get<TeamDetail>(`/teams/${abbr}`),
  teamBoard: (
    abbr: string,
    p: { pick?: number; fit_weight: number; financial_weight: number; available_only: boolean },
  ) =>
    get<TeamBoard>(`/teams/${abbr}/board`, { ...p, limit: 30 }),
  mock: (p: {
    rounds: number;
    strategy: MockStrategy;
    fit_weight: number;
    lottery: "projected" | "random";
    seed?: number;
  }) => get<MockResult>("/mock", { ...p }),
};
