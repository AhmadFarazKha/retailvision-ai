"""RetailVision AI CLI: analyse an image or video, write annotated output + report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .analytics import build_heatmap
from .detector import PersonDetector
from .pipeline import analyse_image, analyse_video, annotate, heatmap_overlay, write_report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="retailvision",
                                description="People counting, tracking and footfall analytics")
    p.add_argument("input", help="image or video file")
    p.add_argument("--model", default="models/buildvision-hazards-v0.3.onnx")
    p.add_argument("--person-class-id", type=int, default=0,
                   help="class index of 'person' in the model (0 for default & COCO)")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--out-dir", default="outputs/run")
    p.add_argument("--frame-stride", type=int, default=1)
    args = p.parse_args(argv)

    if not Path(args.model).exists():
        print(f"Model not found: {args.model}\nRun: python scripts/download_model.py",
              file=sys.stderr)
        return 2
    import cv2
    detector = PersonDetector(args.model, args.person_class_id, args.conf)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = Path(args.input).suffix.lower()
    if suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        image = cv2.imread(args.input)
        if image is None:
            print(f"Cannot read image: {args.input}", file=sys.stderr)
            return 2
        result = analyse_image(detector, image)
        annotated = annotate(image, result["tracks"],
                             f"RetailVision AI | People: {result['people']} | "
                             f"{result['latency_ms']:.0f} ms/frame (CPU)")
        cv2.imwrite(str(out / "annotated.jpg"), annotated)
        summary = {"people": result["people"], "latency_ms": result["latency_ms"],
                   "detections": result["detections"]}
        (out / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print(f"Annotated image: {out / 'annotated.jpg'}")
        return 0
    result = analyse_video(detector, args.input, frame_stride=args.frame_stride)
    summary = result["summary"]
    if result["last_frame"] is not None:
        heat = build_heatmap(result["tracks"], result["width"], result["height"])
        cv2.imwrite(str(out / "heatmap.jpg"),
                    heatmap_overlay(result["last_frame"], heat))
    paths = write_report(summary, str(out))
    print(json.dumps(summary, indent=2))
    print(f"Reports: {paths}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
