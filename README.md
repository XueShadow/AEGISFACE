# AegisFace AI - v0.2 (advanced)

Web-based face presentation-attack detection (liveness): React + TypeScript, FastAPI, OpenCV, ONNX Runtime, SQLite.

> Development baseline. Not certified for access control, payments or identity proofing. Pretrained weights are **not** committed; without them (or if they fail the self-test) every result is `UNCERTAIN`. See `docs/SECURITY.md`.

## What's new in v0.2
| Area | v0.1 | v0.2 |
|---|---|---|
| Detector | Haar cascade | YuNet with 5 landmarks (Haar fallback) |
| Quality | size + exposure | + sharpness, contrast, framing, issue messages |
| PAD | one model, clipped crop | model **ensemble**, Silent-Face crop, disagreement guard |
| Replay cues | none | moire (FFT) + glare, can only lower the score |
| Temporal | one global window (shared by all clients) | **per-session** window, subject-swap reset |
| Active liveness | none | optional randomised head-pose challenge (off by default) |
| API | `/api/verify` | + `/api/session`, restart, `/ws/verify`, API key, rate limit, retention |
| Evaluation | none | APCER / BPCER / ACER / EER script |
| UI | video + result | face overlay, challenge panel, evidence bars, score trace |

## Pipeline
`frame -> detect -> track -> challenge -> quality gate -> PAD ensemble + passive cues -> temporal vote -> policy`

The built-in web app verifies using the PAD ensemble and temporal vote without a head-movement challenge. The backend challenge is retained for custom API clients only; enable it with `REQUIRE_CHALLENGE=true` only when the client can handle its prompts. `SPOOF` from the PAD vote is never overridden by a passed challenge.

## Quick start

**Docker** (builds with the YuNet detector and the MiniFASNet weights, each verified against a pinned SHA-256):
```
docker compose up --build            # API on http://127.0.0.1:8000  (docs at /docs)
```

**From source - Linux / macOS**
```bash
cd backend
python3.11 -m venv ../.venv && source ../.venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/download_models.py --pad     # YuNet (MIT) + MiniFASNet PAD weights (Apache-2.0), hash-verified
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**From source - Windows (PowerShell)**
```powershell
cd backend
py -3.11 -m venv ..\.venv ; ..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python scripts\download_models.py --pad
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Frontend** (any OS): `cd frontend && npm ci && npm run dev` -> http://localhost:5173

Then open `GET /api/health` and confirm `pad_model: "ready"` and `model_selftest.status: "passed"`.
`--pad` is opt-in so you make the licence decision yourself (see `models/MODEL_SETUP.md`). Upgrading from v0.1: the SQLite table is migrated automatically.

## Safety rails (fail closed)
| Risk | What happens |
|---|---|
| Wrong/swapped PAD file, wrong live-class index | Input/output shape and class index are validated on load, and a **startup self-test** runs each model on a bundled real and a bundled spoof image. Any failure disables scoring: every verdict is `UNCERTAIN` and `/api/health` says why. |
| Tampered or truncated model download | `download_models.py` checks pinned SHA-256 hashes and deletes mismatches (including Git-LFS pointer files). |
| Uncalibrated scores | Platt scaling is built in (`CALIBRATION_A/B`, identity by default). Fit it on your own data with `scripts.evaluate --fit-calibration`. |
| Rate-limit evasion / table flooding | Per-client token bucket; IPv6 clients share a /64 bucket; flooding with new keys cannot reset a throttled client. `X-Forwarded-For` is ignored unless `TRUSTED_PROXIES` is set. |
| Session exhaustion / immortal sessions | Per-IP session quota (a client only evicts its own sessions) and an absolute `SESSION_MAX_AGE_S`. |
| Plain HTTP | `REQUIRE_HTTPS=true` rejects HTTP (health probe excepted) and sends HSTS. Responses are `Cache-Control: no-store`. |
| Vulnerable dependencies | Pinned, `pip-audit` / `npm audit` clean, and re-checked in CI. |

## Deploying beyond localhost
- Terminate TLS (`docker compose --profile https up`, see `deploy/Caddyfile`), set `REQUIRE_HTTPS=true` and `TRUSTED_PROXIES`.
- **`VITE_API_KEY` is not a secret**: anything compiled into the browser bundle is readable by every visitor. Keep `API_KEY` on the server/proxy side and put a real user gate (basic auth, SSO) in front if the API is reachable from the internet. The Caddy example injects the key server-side but does not by itself identify users.
- Run a single worker (sessions and rate limits are in-memory) or move both to Redis.

## API
- `POST /api/session` -> `{session_id, challenge}` (`challenge` is null unless `REQUIRE_CHALLENGE=true`)
- `POST /api/verify` multipart `frame` (+ `session_id`) -> result, `face_box`, `landmarks`, `signals`, `challenge`, `trace`, `latency_ms`. Without a session it is single-frame and cannot return LIVE while a challenge is required.
- `POST /api/session/{id}/restart` - restart the optional challenge
- `WS /ws/verify?session_id=...` - binary JPEG in, JSON out (same payload)
- `GET /api/health`, `/api/stats`, `/api/history`; `DELETE /api/history` (needs `API_KEY`)
- Set `API_KEY` to require `X-API-Key`. The WebSocket takes the same header (browsers cannot set it; use REST or a header-injecting proxy).

## Evaluate on your own data
```
python -m scripts.evaluate --live data/eval/live --spoof data/eval/spoof --max-apcer 0.01
python -m scripts.evaluate --live data/eval/live --spoof data/eval/spoof --fit-calibration   # prints CALIBRATION_A/B
```
Reports APCER/BPCER/ACER at your threshold, the EER, and the threshold meeting an APCER target. Fit calibration on one split and report error rates on a held-out split; a calibrated score assumes a 50/50 live/attack prior.

## Tests
```
cd backend && pip install -r requirements-dev.txt && PYTHONPATH=. pytest -q    # PowerShell: $env:PYTHONPATH="."
cd ../frontend && npm run build
```

## Known limits
Head-pose prompts can be replayed or synthesised; blink/smile need a dense-landmark model; passive cues are uncalibrated heuristics; sessions and rate limits are in-memory (single worker). Details in `docs/SECURITY.md`.
