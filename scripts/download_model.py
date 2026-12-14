"""Download the default person-detection model (ONNX) from Hugging Face.

Default: constructelligence/construction-site-safety-hazards v0.3 (YOLOv8s),
used here for its Person class (index 0, person mAP@50 0.908 on its held-out
set). Weights are AGPL-3.0, which is why this repository is AGPL-3.0.
Model card: https://huggingface.co/constructelligence/construction-site-safety-hazards

For a pure retail deployment you can swap in any COCO YOLO ONNX export
(person = class 0) with --model / --person-class-id; see README.
Weights are downloaded, not committed to git.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODEL_URL = ("https://huggingface.co/constructelligence/construction-site-safety-hazards/"
             "resolve/main/buildvision-hazards-v0.3.onnx")
DEST = Path(__file__).resolve().parent.parent / "models" / "buildvision-hazards-v0.3.onnx"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and DEST.stat().st_size > 1_000_000:
        print(f"Model already present: {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
        return 0
    print(f"Downloading model from {MODEL_URL}")
    request = urllib.request.Request(MODEL_URL, headers={"User-Agent": "RetailVisionAI/0.1"})
    with urllib.request.urlopen(request) as response, DEST.open("wb") as fh:
        while chunk := response.read(1024 * 256):
            fh.write(chunk)
    print(f"Saved {DEST} ({DEST.stat().st_size / 1e6:.1f} MB)")
    print(f"SHA256: {hashlib.sha256(DEST.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
