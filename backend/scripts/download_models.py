"""Fetch model files into backend/weights/ and verify them against pinned SHA-256 hashes.

    python scripts/download_models.py          # YuNet face detector (MIT, OpenCV Zoo)
    python scripts/download_models.py --pad    # + MiniFASNetV2 / V1SE PAD weights

A file whose hash does not match is deleted and never loaded, so a tampered mirror, a truncated download or
a Git LFS pointer cannot end up in the pipeline.

Licences: YuNet is MIT. The MiniFASNet ONNX files are published by github.com/yakhyo/face-anti-spoofing
(Apache-2.0, derived from minivision-ai/Silent-Face-Anti-Spoofing, Apache-2.0). `--pad` is opt-in so that you
make that licence decision yourself; see ../models/MODEL_SETUP.md.
"""
import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "weights"

# name -> (url, sha256, size_bytes)
DETECTOR = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4", 232589),
}
PAD = {
    "MiniFASNetV2.onnx": (
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx",
        "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907", 1743581),
    "MiniFASNetV1SE.onnx": (
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV1SE.onnx",
        "ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676", 1742335),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, url: str, digest: str, size: int) -> bool:
    out = DEST / name
    if out.exists() and sha256_file(out) == digest:
        print(f"ok       {name} (hash verified)")
        return True
    if out.exists():
        print(f"replace  {name}: existing file does not match the pinned hash")
    print(f"download {url}")
    tmp = out.with_suffix(out.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            read = 0
            while chunk := r.read(1 << 20):
                read += len(chunk)
                if read > size * 2:                         # refuse absurdly large responses
                    raise ValueError("response is much larger than expected")
                f.write(chunk)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"FAILED   {name}: {exc}. Download it manually, place it in {DEST} and re-run to verify.")
        return False
    got = sha256_file(tmp)
    if got != digest:
        head = tmp.read_bytes()[:40]
        tmp.unlink(missing_ok=True)
        why = " (looks like a Git LFS pointer, not the model)" if head.startswith(b"version https://git-lfs") else ""
        print(f"REJECTED {name}: sha256 {got[:16]}... != pinned {digest[:16]}...{why}")
        return False
    tmp.replace(out)
    print(f"saved    {name} ({out.stat().st_size // 1024} KiB, sha256 verified)")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pad", action="store_true", help="also download the MiniFASNet PAD weights (Apache-2.0)")
    a = ap.parse_args()
    DEST.mkdir(exist_ok=True)
    ok = all([fetch(n, *meta) for n, meta in {**DETECTOR, **(PAD if a.pad else {})}.items()])
    if ok and a.pad:
        print("\nNext: start the backend and check GET /api/health -> model_selftest.status == 'passed'.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
