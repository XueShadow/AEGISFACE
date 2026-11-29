# Anti-spoof model setup

AegisFace does not bundle pretrained weights. Obtain a compatible MiniFASNetV2 ONNX file from a repository/release whose license and provenance you have checked.

Reference implementation (vendored for the self-test samples and licence text): `models/face-anti-spoofing-main/`,
upstream <https://github.com/yakhyo/face-anti-spoofing> (Apache-2.0, based on minivision-ai/Silent-Face-Anti-Spoofing).

**Recommended:** `python backend/scripts/download_models.py --pad` downloads the YuNet detector and both PAD weights
and verifies each against a pinned SHA-256. Manual route: download from
<https://github.com/yakhyo/face-anti-spoofing/releases/tag/weights> into `backend/weights/` and run the same script to check hashes.

Verified against the reference release (V2 and V1SE, `input [N,3,80,80]` float32 BGR 0-255, `output [N,3]`):
class order is `[0: spoof, 1: real, 2: spoof]`, so `LIVE_CLASS_INDEX=1` is correct, crop scale 2.7 (V2) / 4.0 (V1SE).
On the reference samples the real face scores 0.996 / 0.999 live and the two attacks at most 0.055.

`PAD_SELFTEST=true` (default) repeats that check on every start-up; on failure the service stays up but returns only `UNCERTAIN`
and `/api/health` reports the reason. Do not assume the model is calibrated for your camera: evaluate and calibrate on your own data.

The adapter assumes 80x80 NCHW float32 BGR input with pixel values in [0,255]. Shape and live-index range are validated on load and the self-test checks the class order; for any *other* ONNX file, confirm preprocessing yourself and update `backend/app/core/liveness.py` and `.env`.

Until a compatible model is installed, API results intentionally remain UNCERTAIN.

---

## v0.2 additions

**Face detector (landmarks).** Head-pose challenges need 5-point landmarks from YuNet:

    cd backend && python scripts/download_models.py

(hash-pinned; the file is stored in Git LFS upstream, so a plain `raw` download can silently return a pointer file - the script rejects that). Without it the system falls back to Haar (no landmarks) and, while `REQUIRE_CHALLENGE=true`, will never return LIVE.

**Ensemble.** `PAD_MODELS` accepts several `file:crop_scale:live_index` entries. The reference MiniFASNetV2 uses crop scale 2.7 and MiniFASNetV1SE uses 4.0. Scores are averaged and the spread between members is reported; a spread above `MODEL_DISAGREEMENT_LIMIT` withholds evidence. Verify each file's class order yourself.

**Calibrate on your data** before trusting any threshold:

    cd backend
    python -m scripts.evaluate --live data/eval/live --spoof data/eval/spoof --max-apcer 0.01
