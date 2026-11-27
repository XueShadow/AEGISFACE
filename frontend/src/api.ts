import type { Health, HistoryItem, Stats, VerifyResponse } from "./types";
const API = import.meta.env.VITE_API_URL || "http://localhost:8000";
export async function getHealth(): Promise<Health> {
  const r = await fetch(`${API}/api/health`); if (!r.ok) throw new Error("Backend unavailable"); return r.json();
}
export async function getStats(): Promise<Stats> {
  const r = await fetch(`${API}/api/stats`); if (!r.ok) throw new Error("Stats unavailable"); return r.json();
}
export async function getHistory(): Promise<HistoryItem[]> {
  const r = await fetch(`${API}/api/history?limit=12`); if (!r.ok) throw new Error("History unavailable"); return r.json();
}
export async function verifyFrame(blob: Blob): Promise<VerifyResponse> {
  const form = new FormData(); form.append("frame", blob, "camera-frame.jpg");
  const r = await fetch(`${API}/api/verify`, { method: "POST", body: form });
  if (!r.ok) throw new Error((await r.json()).detail || "Verification request failed");
  return r.json();
}
