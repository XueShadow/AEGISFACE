export type Result = "LIVE" | "SPOOF" | "UNCERTAIN";
export interface VerifyResponse {
  id: number; result: Result; live_score: number | null; face_quality: number;
  reason: string; face_box: number[] | null; model_ready: boolean;
}
export interface Health { status: string; detector: string; pad_model: string; model_error?: string | null; }
export interface Stats { total: number; live: number; spoof: number; uncertain: number; }
export interface HistoryItem {
  id: number; result: Result; live_score: number | null; face_quality: number;
  reason: string; created_at: string;
}
