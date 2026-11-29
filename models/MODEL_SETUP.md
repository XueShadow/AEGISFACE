# Anti-spoof model setup

AegisFace does not bundle pretrained weights. Obtain a compatible MiniFASNetV2 ONNX file from a repository/release whose license and provenance you have checked.

Suggested inference reference:
c:\Users\dakee\Downloads\face-anti-spoofing-main\face-anti-spoofing-main

That repository documents MiniFASNetV2 and ONNX inference, with a crop scale of 2.7. Follow its own preprocessing implementation for the exact weight you choose.

1. Download the MiniFASNetV2 ONNX weight from the repository's model-weight section.
2. Place it at `backend/weights/MiniFASNetV2.onnx`.
3. Confirm the model input tensor shape, channel order, normalization, output shape, and class mapping using the repository's inference code.
4. Set `LIVE_CLASS_INDEX` to the verified live-class index in `backend/.env`.
5. Run the sample real/fake test images provided by the model project. Do not assume the model is calibrated for your camera.

The adapter currently assumes 80x80 NCHW float32 BGR input with pixel values in [0,255], crop scale 2.7, and class index 1 as live for the documented reference release. This must be checked against the exact ONNX file. If preprocessing or class ordering differs, update `backend/app/core/liveness.py` and `.env` before trusting results.

Until a compatible model is installed, API results intentionally remain UNCERTAIN.

---

## v0.2 additions

**Face detector (landmarks).** Head-pose challenges need 5-point landmarks from YuNet:

    cd backend && python scripts/download_models.py

or download `face_detection_yunet_2023mar.onnx` from the OpenCV Zoo (`models/face_detection_yunet`) and put it in `backend/weights/`. Without it the system falls back to Haar (no landmarks) and, while `REQUIRE_CHALLENGE=true`, will never return LIVE.

**Ensemble.** `PAD_MODELS` accepts several `file:crop_scale:live_index` entries. The reference MiniFASNetV2 uses crop scale 2.7 and MiniFASNetV1SE uses 4.0. Scores are averaged and the spread between members is reported; a spread above `MODEL_DISAGREEMENT_LIMIT` withholds evidence. Verify each file's class order yourself.

**Calibrate on your data** before trusting any threshold:

    cd backend
    python -m scripts.evaluate --live data/eval/live --spoof data/eval/spoof --max-apcer 0.01
