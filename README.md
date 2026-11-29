# AegisFace AI - v0.2 (advanced)

Web-based face presentation-attack detection (liveness): React + TypeScript, FastAPI, OpenCV, ONNX Runtime, SQLite.

> Development baseline. Not certified for access control, payments or identity proofing. Pretrained weights are **not** bundled; without them every result is `UNCERTAIN`. See `docs/SECURITY.md`.

## What's new in v0.2
| Area | v0.1 | v0.2 |
|---|---|---|
| Detector | Haar cascade | YuNet with 5 landmarks (Haar fallback) |
| Quality | size + exposure | + sharpness, contrast, framing, issue messages |
| PAD | one model, clipped crop | model **ensemble**, Silent-Face crop, disagreement guard |
| Replay cues | none | moire (FFT) + glare, can only lower the score |
| Temporal | one global window (shared by all clients) | **per-session** window, subject-swap reset |
| Active liveness | none | randomised head-pose challenge (turn L/R, tilt up/down) |
| API | `/api/verify` | + `/api/session`, restart, `/ws/verify`, API key, rate limit, retention |
| Evaluation | none | APCER / BPCER / ACER / EER script |
| UI | video + result | face overlay, challenge panel, evidence bars, score trace |

## Pipeline
`frame -> detect -> track -> challenge -> quality gate -> PAD ensemble + passive cues -> temporal vote -> policy`

`LIVE` is returned only when the temporal vote is LIVE **and** the challenge has passed (`REQUIRE_CHALLENGE=true`). `SPOOF` from the PAD vote is never overridden by a passed challenge.

## Setup (PowerShell)
```
cd backend
py -3.11 -m venv ..\.venv ; ..\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python scripts\download_models.py          # YuNet detector
# put MiniFASNetV2.onnx (+ MiniFASNetV1SE.onnx) in backend\weights\  (models\MODEL_SETUP.md)
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
```
cd frontend ; npm install ; npm run dev      # http://localhost:5173
```
Upgrading from v0.1: the SQLite table is migrated automatically (new columns added).

## API
- `POST /api/session` -> `{session_id, challenge}`
- `POST /api/verify` multipart `frame` (+ `session_id`) -> result, `face_box`, `landmarks`, `signals`, `challenge`, `trace`, `latency_ms`. Without a session it is single-frame and cannot return LIVE while a challenge is required.
- `POST /api/session/{id}/restart` - new challenge
- `WS /ws/verify?session_id=...` - binary JPEG in, JSON out (same payload)
- `GET /api/health`, `/api/stats`, `/api/history`; `DELETE /api/history` (needs `API_KEY`)
- Set `API_KEY` to require `X-API-Key` (frontend: `VITE_API_KEY`).

## Evaluate on your own data
```
python -m scripts.evaluate --live data/eval/live --spoof data/eval/spoof --max-apcer 0.01
```
Reports APCER/BPCER/ACER at your threshold, the EER, and the threshold meeting an APCER target. Calibrate before trusting any score.

## Tests
```
cd backend ; $env:PYTHONPATH="." ; pytest -q      # 33 tests, no weights needed
cd ..\frontend ; npm run build
```

## Known limits
Head-pose prompts can be replayed or synthesised; blink/smile need a dense-landmark model; passive cues are uncalibrated heuristics; sessions and rate limits are in-memory (single worker). Details in `docs/SECURITY.md`.
