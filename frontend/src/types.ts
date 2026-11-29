export type Result = "LIVE" | "SPOOF" | "UNCERTAIN";
export type ChallengeStatus = "none" | "in_progress" | "passed" | "expired";

export interface Challenge {
  required: boolean; status: ChallengeStatus; steps: string[]; index: number; total: number;
  current: string | null; instruction: string | null; remaining_s: number; neutral_ok: boolean;
}
export interface Signals {
  models: Record<string, number>; disagreement: number;
  passive: { moire: number; glare: number; risk: number } | null;
  quality_issues: string[]; pose: { yaw: number; pitch: number; roll: number } | null; detector: string;
}
export interface VerifyResponse {
  id: number; result: Result; live_score: number | null; face_quality: number; reason: string;
  face_box: number[] | null; landmarks: number[][] | null; image_size: [number, number];
  model_ready: boolean; session_id: string | null; latency_ms: number;
  signals: Signals; challenge: Challenge; trace: number[];
}
export interface SessionInfo { session_id: string; challenge: Challenge | null; ttl_s: number; }
export interface Health {
  status: string; version?: string; detector: string; detector_backend?: string; detector_note?: string | null;
  landmarks?: boolean; pad_model: string; pad_models?: Record<string, string>; model_error?: string | null;
  challenge_required?: boolean; auth_enabled?: boolean;
  decision_thresholds?: { live: number; spoof: number };
}
export interface Stats { total: number; live: number; spoof: number; uncertain: number; avg_latency_ms?: number | null; }
export interface HistoryItem {
  id: number; result: Result; live_score: number | null; face_quality: number; reason: string; created_at: string;
  session_id?: string | null; challenge_status?: string | null; latency_ms?: number | null;
}
