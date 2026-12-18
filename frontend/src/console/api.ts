export type BackendStatus = "checking" | "live" | "offline";

export interface HealthInfo {
  status?: string;
  backend_mode?: string;
  configured_mode?: string;
  provider?: string;
  student_model?: string;
  teacher_model?: string;
  judge_mode?: string;
  fallback_reason?: string;
  ledger_wal?: boolean;
  persisted_traces?: number;
  audit_entries?: number;
  audit_key_id?: string;
  auth_configured?: boolean;
  profiles?: string[];
}

export class ApiRequestError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiRequestError";
    this.status = status;
  }
}

export async function requestJson<T>(
  apiBase: string,
  path: string,
  init: RequestInit = {},
  timeoutMs = 7000,
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const headers = new Headers(init.headers);
    if (init.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }
    const res = await fetch(`${apiBase}${path}`, {
      ...init,
      headers,
      signal: controller.signal,
    });
    const text = await res.text();
    let parsed: unknown = null;
    if (text) {
      try {
        parsed = JSON.parse(text);
      } catch {
        parsed = null;
      }
    }
    if (!res.ok) {
      const detail =
        parsed && typeof parsed === "object" && "detail" in parsed
          ? String((parsed as { detail: unknown }).detail)
          : `HTTP ${res.status}`;
      throw new ApiRequestError(detail, res.status);
    }
    return parsed as T;
  } catch (error) {
    if (error instanceof ApiRequestError) throw error;
    if (error instanceof DOMException && error.name === "AbortError") {
      throw new ApiRequestError("Request timed out", 0);
    }
    throw new ApiRequestError(error instanceof Error ? error.message : "Network error", 0);
  } finally {
    window.clearTimeout(timer);
  }
}

export function getJson<T>(apiBase: string, path: string, timeoutMs = 7000): Promise<T> {
  return requestJson<T>(apiBase, path, { method: "GET" }, timeoutMs);
}

export function postJson<T>(
  apiBase: string,
  path: string,
  body: unknown,
  timeoutMs = 12000,
): Promise<T> {
  return requestJson<T>(
    apiBase,
    path,
    { method: "POST", body: JSON.stringify(body) },
    timeoutMs,
  );
}

export function apiErrorText(error: unknown): string {
  if (error instanceof ApiRequestError) {
    return error.status ? `HTTP ${error.status}: ${error.message}` : error.message;
  }
  return error instanceof Error ? error.message : "Unknown error";
}
