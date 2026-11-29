# Security and privacy notes (v0.2)

AegisFace AI is still a development baseline, not a certified biometric security product. A webcam PAD score alone must not unlock doors, approve payments, or establish legal identity.

## What v0.2 adds
- Per-session state (temporal vote + challenge). v0.1 shared one global state across all clients.
- Randomised head-pose challenge from `secrets`, with neutral-pose-first, hold frames, deadline, and restart on face swap / multiple faces.
- Ensemble PAD with disagreement guard; heuristic replay cues (moire, glare) that can only lower a score.
- Optional `API_KEY` (`X-API-Key`), per-IP rate limit, in-process. `DELETE /api/history` is disabled unless `API_KEY` is set.
- Metadata-only audit rows (result, scores, latency, challenge status). Retention purge (`RETENTION_DAYS`).
- Offline APCER/BPCER/ACER/EER evaluation (`scripts/evaluate.py`).

## Known limits
- Head-pose prompts can be replayed or synthesised (deepfake/injection attacks). They raise the bar; they do not prove liveness. Combine with a temporal/video PAD model and device-attestation for high assurance.
- Blink/smile challenges need a dense landmark model; YuNet gives 5 points only.
- Passive cues are uncalibrated heuristics.
- Rate limiter and sessions are in-memory: use one worker, or move both to Redis.
- Frames are processed in memory and never written to disk. Do not store crops or video without consent and a retention policy.
- Serve over HTTPS, restrict CORS, put the API behind authentication before any internet exposure, and evaluate across lighting, cameras, skin tones, ages and attack instruments.
