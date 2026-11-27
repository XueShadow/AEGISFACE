# AegisFace AI

Web-based face presentation-attack detection starter using React + TypeScript, FastAPI, OpenCV, ONNX Runtime, and SQLite.

## Important status

This source package is a runnable development baseline. It includes the web dashboard, camera capture, API, face detector, database, history, and an ONNX MiniFASNet adapter. Pretrained model weights are deliberately not bundled. Until a compatible and verified ONNX model is installed, the system returns `UNCERTAIN` rather than claiming liveness.

This is not certified for access control, payments, identity proofing, or other high-risk decisions.

## Requirements

- Windows 10/11
- Python 3.11 recommended
- Node.js 20 LTS or newer
- A webcam
- Internet connection for dependency installation

## 1. Backend setup (PowerShell)

```powershell
cd AegisFace-AI
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
cd backend
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

If PowerShell blocks activation, run this once in the current terminal:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

API documentation: http://127.0.0.1:8000/docs
Health check: http://127.0.0.1:8000/api/health

## 2. Frontend setup (second PowerShell terminal)

```powershell
cd AegisFace-AI\frontend
npm install
npm run dev
```

Open http://localhost:5173 and allow camera permission.

## 3. Install the PAD model

Read `models/MODEL_SETUP.md`. Download a compatible MiniFASNetV2 ONNX model from the referenced project after checking its license and model provenance. Put it at:

`backend/weights/MiniFASNetV2.onnx`

Restart the backend. Check `/api/health` and confirm `pad_model` is `ready`. Verify the input preprocessing and live class index against the exact weight release before using scores.

## 4. Run tests

With backend virtual environment activated and current directory `backend`:
```powershell
$env:PYTHONPATH="."
pytest -q
```

Frontend production build:
```powershell
cd ..\frontend
npm run build
```

## 5. API endpoints

- `GET /api/health` — backend and model readiness
- `POST /api/verify` — multipart image field named `frame`
- `GET /api/history?limit=20` — recent verification metadata
- `GET /api/stats` — aggregate counters

## 6. Current implementation boundaries

- Haar cascade face detection is a lightweight baseline, not production-grade.
- Verification is frame-level; multi-frame temporal aggregation and randomized active challenges are planned next.
- The MiniFASNet adapter expects 80x80 BGR NCHW float32 inputs with pixels in [0,255]. Confirm this against the selected model.
- The live-class index defaults to 1 but must be verified for the selected ONNX export.
- Model scores are not calibrated probabilities of a real person.
- SQLite stores result metadata only. Camera frames are not written to disk.
- The dashboard polls one frame about every 1.4 seconds; this is intentionally conservative for a CPU laptop.

## 7. Production hardening checklist

Before public deployment: replace Haar with a robust detector, add a temporal PAD model and randomized challenge-response, calibrate thresholds on held-out datasets, evaluate APCER/BPCER, add authentication and rate limiting, enforce HTTPS, implement retention/deletion controls, add audit logging, and conduct security/privacy review.
