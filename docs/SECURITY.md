# Security and privacy notes (v0.2.1)

AegisFace AI is still a development baseline, not a certified biometric security product. A webcam PAD score alone must not unlock doors, approve payments, or establish legal identity.

## What v0.2 adds
- Per-session state (temporal vote + challenge). v0.1 shared one global state across all clients.
- Randomised head-pose challenge from `secrets`, with neutral-pose-first, hold frames, deadline, and restart on face swap / multiple faces.
- Ensemble PAD with disagreement guard; heuristic replay cues (moire, glare) that can only lower a score.
- Optional `API_KEY` (`X-API-Key`), per-IP rate limit, in-process. `DELETE /api/history` is disabled unless `API_KEY` is set.
- Metadata-only audit rows (result, scores, latency, challenge status). Retention purge (`RETENTION_DAYS`).
- Offline APCER/BPCER/ACER/EER evaluation (`scripts/evaluate.py`).

## What v0.2.1 adds
- Model files validated on load; startup self-test on a bundled real/spoof pair; failure disables scoring (fail closed).
- Hash-pinned model downloads; `pip-audit` and `npm audit` in CI; dependencies upgraded past known advisories (Starlette, python-multipart, python-dotenv).
- Rate limiter that cannot be reset by key flooding, IPv6 /64 bucketing, trusted-proxy-only `X-Forwarded-For`.
- Per-IP session quota and absolute session lifetime; WebSocket survives non-binary frames.
- Optional `REQUIRE_HTTPS` + HSTS, `no-store` / `nosniff` / `X-Frame-Options` headers.
- Platt calibration tooling (`CALIBRATION_A/B`, `scripts.evaluate --fit-calibration`).

## Known limits
- Head-pose prompts can be replayed or synthesised (deepfake/injection attacks). They raise the bar; they do not prove liveness. Combine with a temporal/video PAD model and device-attestation for high assurance.
- Blink/smile challenges need a dense landmark model; YuNet gives 5 points only.
- Passive cues are uncalibrated heuristics.
- Rate limiter and sessions are in-memory: use one worker, or move both to Redis.
- A challenge is checked once per session. Someone who completes it and then swaps in an attack at the same position is stopped only by the PAD ensemble, not the challenge; re-verify at the point of any high-value action.
- The browser has no secret: `VITE_API_KEY` is public. Gate internet-facing deployments with real user authentication.
- The self-test is a two-image sanity check, not an accuracy measurement. Run `scripts.evaluate` on your own cameras and attack types.
- Frames are processed in memory and never written to disk. Do not store crops or video without consent and a retention policy.
- Serve over HTTPS, restrict CORS, put the API behind authentication before any internet exposure, and evaluate across lighting, cameras, skin tones, ages and attack instruments.
