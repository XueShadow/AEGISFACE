import type { Health, HistoryItem, SessionInfo, Stats, VerifyResponse } from "./types";
const API = import.meta.env.VITE_API_URL || "http://localhost:8000";
// WARNING: anything in VITE_* is compiled into the public bundle - treat this key as visible to every visitor.
const KEY = import.meta.env.VITE_API_KEY as string | undefined;
const headers = (): HeadersInit => (KEY ? { "X-API-Key": KEY } : {});

async function get<T>(path: string, err: string): Promise<T> {
  const r = await fetch(`${API}${path}`, { headers: headers() });
  if (!r.ok) throw new Error(err);
  return r.json();
}
export const getHealth = () => get<Health>("/api/health", "Backend unavailable");
export const getStats = () => get<Stats>("/api/stats", "Stats unavailable");
export const getHistory = () => get<HistoryItem[]>("/api/history?limit=12", "History unavailable");

export async function createSession(): Promise<SessionInfo> {
  const r = await fetch(`${API}/api/session`, { method: "POST", headers: headers() });
  if (!r.ok) throw new Error("Could not create a verification session");
  return r.json();
}
export async function restartSession(id: string): Promise<SessionInfo> {
  const r = await fetch(`${API}/api/session/${id}/restart`, { method: "POST", headers: headers() });
  if (!r.ok) throw new Error("SESSION_GONE");
  return r.json();
}
export async function verifyFrame(blob: Blob, sessionId: string): Promise<VerifyResponse> {
  const form = new FormData();
  form.append("frame", blob, "camera-frame.jpg");
  form.append("session_id", sessionId);
  const r = await fetch(`${API}/api/verify`, { method: "POST", body: form, headers: headers() });
  if (r.status === 404) throw new Error("SESSION_GONE");
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "Verification request failed");
  return r.json();
}
