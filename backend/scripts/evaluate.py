"""Offline PAD evaluation.

    python -m scripts.evaluate --live data/eval/live --spoof data/eval/spoof [--max-apcer 0.01]

Runs detector + PAD ensemble on every image (stateless, no challenge) and reports APCER / BPCER /
ACER / EER and a threshold recommendation. Use YOUR cameras and attack instruments; scores from public
weights are not calibrated for your deployment.
"""
import argparse
import json
from pathlib import Path

import cv2

from app import config as C
from app.core.detector import FaceDetector
from app.core.liveness import PADEnsemble
from app.core.metrics import acer, apcer_bpcer, eer, threshold_for_apcer

EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def scores_for(folder: Path, det, ens):
    out, skipped = [], 0
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() not in EXT:
            continue
        img = cv2.imread(str(p))
        faces = det.detect(img) if img is not None else []
        if len(faces) != 1:
            skipped += 1
            continue
        res = ens.predict(img, faces[0].box)
        if res is None:
            skipped += 1
            continue
        out.append(res.mean)
    return out, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", type=Path, required=True)
    ap.add_argument("--spoof", type=Path, required=True)
    ap.add_argument("--threshold", type=float, default=C.LIVE_THRESHOLD)
    ap.add_argument("--max-apcer", type=float, default=0.01)
    a = ap.parse_args()
    det = FaceDetector(C.DETECTOR_MODEL_PATH, C.DETECTOR_SCORE_THRESHOLD)
    ens = PADEnsemble.from_config(C.WEIGHTS_DIR, C.PAD_MODELS, C.MODEL_PATH, C.LIVE_CLASS_INDEX)
    if not ens.ready:
        raise SystemExit(f"PAD model not ready: {ens.load_error}")
    live, ls = scores_for(a.live, det, ens)
    spoof, ss = scores_for(a.spoof, det, ens)
    if not live or not spoof:
        raise SystemExit("Need at least one usable live and one usable spoof image.")
    e, et = eer(live, spoof)
    t, ap_, bp_ = threshold_for_apcer(live, spoof, a.max_apcer)
    apc, bpc = apcer_bpcer(live, spoof, a.threshold)
    print(json.dumps({
        "samples": {"live": len(live), "spoof": len(spoof), "skipped_live": ls, "skipped_spoof": ss},
        "at_configured_threshold": {"threshold": a.threshold, "APCER": round(apc, 4), "BPCER": round(bpc, 4),
                                    "ACER": round(acer(live, spoof, a.threshold), 4)},
        "EER": {"value": round(e, 4), "threshold": round(et, 4)},
        f"threshold_for_APCER<={a.max_apcer}": {"threshold": round(t, 4), "APCER": round(ap_, 4), "BPCER": round(bp_, 4)},
    }, indent=2))


if __name__ == "__main__":
    main()
