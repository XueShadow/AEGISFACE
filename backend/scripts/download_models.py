"""Fetch the YuNet face detector (MIT, OpenCV Zoo) into backend/weights/.

PAD weights are NOT downloaded automatically: pick a MiniFASNet ONNX release whose licence and
provenance you have checked (see ../models/MODEL_SETUP.md).
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "weights"
YUNET = ("face_detection_yunet_2023mar.onnx",
         "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx")


def main():
    DEST.mkdir(exist_ok=True)
    name, url = YUNET
    out = DEST / name
    if out.exists() and out.stat().st_size > 100_000:
        print(f"{name} already present"); return 0
    print(f"Downloading {url}")
    try:
        data = urllib.request.urlopen(url, timeout=60).read()
    except Exception as exc:
        print(f"Download failed ({exc}). Fetch the file manually from the OpenCV Zoo and place it in {DEST}.")
        return 1
    if len(data) < 100_000 or data.startswith(b"version https://git-lfs"):
        print("Download looks like a Git LFS pointer, not the model. Download it manually from the OpenCV Zoo repo.")
        return 1
    out.write_bytes(data)
    print(f"Saved {out} ({len(data)//1024} KiB, sha256 {hashlib.sha256(data).hexdigest()[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
