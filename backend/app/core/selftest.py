"""Reference self-test for PAD models.

The ONNX files are third-party artefacts, so a wrong class index, a wrong crop scale or a swapped file
would silently invert or scramble every verdict. This check runs each loaded model on a known real face
and a known presentation attack and requires the live class to win on the real one and lose on the fake.

It is a *sanity* check (two images), not an accuracy evaluation - use scripts/evaluate.py for that.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import cv2

APP_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = APP_DIR.parent if APP_DIR.name == "backend" else APP_DIR
SAMPLE_PATH = Path("models") / "face-anti-spoofing-main" / "assets"
SAMPLE_DIR = next(
    (candidate for candidate in (APP_DIR / SAMPLE_PATH, REPO_ROOT / SAMPLE_PATH) if candidate.is_dir()),
    REPO_ROOT / SAMPLE_PATH,
)
REAL_SAMPLE = "image_T1.jpg"     # genuine face
FAKE_SAMPLE = "image_F2.jpg"     # presentation attack


@dataclass
class SelfTestResult:
    status: str                                  # "passed" | "failed" | "skipped"
    detail: str = ""
    members: dict = field(default_factory=dict)  # name -> {"real_live": p, "fake_live": p, "ok": bool}

    @property
    def ok(self) -> bool:
        return self.status != "failed"


def run_selftest(ensemble, detector, sample_dir: Path = SAMPLE_DIR) -> SelfTestResult:
    real_p, fake_p = Path(sample_dir) / REAL_SAMPLE, Path(sample_dir) / FAKE_SAMPLE
    if not (real_p.exists() and fake_p.exists()):
        return SelfTestResult("skipped", f"reference samples not found in {sample_dir}")
    boxes = {}
    for key, path in (("real", real_p), ("fake", fake_p)):
        img = cv2.imread(str(path))
        faces = detector.detect(img) if img is not None else []
        if len(faces) != 1:
            return SelfTestResult("skipped", f"detector found {len(faces)} faces in the {key} sample")
        boxes[key] = (img, faces[0].box)

    members, failures = {}, []
    for m in ensemble.members:
        if not m.ready:
            continue
        pr = m.class_probs(*boxes["real"])
        pf = m.class_probs(*boxes["fake"])
        if pr is None or pf is None:
            failures.append(f"{m.name}: no output")
            continue
        real_live, fake_live = float(pr[m.live_index]), float(pf[m.live_index])
        ok = real_live >= 0.5 and fake_live < 0.5
        members[m.name] = {"real_live": round(real_live, 3), "fake_live": round(fake_live, 3), "ok": ok,
                           "real_argmax": int(pr.argmax())}
        if not ok:
            hint = (f" (argmax on the real sample is class {int(pr.argmax())}; "
                    f"check LIVE class index / crop scale {m.scale})")
            failures.append(f"{m.name}: live={real_live:.2f} on real, {fake_live:.2f} on fake{hint}")
    if not members and not failures:
        return SelfTestResult("skipped", "no PAD model loaded")
    if failures:
        return SelfTestResult("failed", "; ".join(failures), members)
    return SelfTestResult("passed", "all PAD models separate the reference real/fake samples", members)
