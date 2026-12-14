"""Regenerate RetailVision AI demo assets.

Two honest halves:
1. REAL detection: the ONNX person detector runs on the sample photos in
   assets/samples/ -> outputs/annotated_*.jpg with measured CPU latency.
2. SIMULATED tracking stream (clearly labeled): synthetic shopper paths feed
   the real Tracker + analytics code -> entry/exit counts, zone dwell,
   heatmap, dashboard and report. This verifies tracking/analytics without
   claiming the synthetic paths are camera footage. Point the CLI at real
   store video for production numbers.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from retailvision.analytics import build_heatmap, summarise  # noqa: E402
from retailvision.detector import Detection, PersonDetector  # noqa: E402
from retailvision.pipeline import (DEFAULT_ZONES_REL, analyse_image, annotate,  # noqa: E402
                                   heatmap_overlay, scale_zones, write_report)
from retailvision.tracker import Tracker  # noqa: E402

OUT = ROOT / "outputs"
W, H, FPS = 1280, 720, 25
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def find_model() -> Path:
    local = ROOT / "models" / "buildvision-hazards-v0.3.onnx"
    if local.exists():
        return local
    sibling = ROOT.parent / "visionguard-ai" / "models" / "buildvision-hazards-v0.3.onnx"
    if sibling.exists():
        return sibling
    raise SystemExit("Model not found — run: python scripts/download_model.py")


def simulated_stream():
    """Synthetic shoppers: (start_x, path_fn) walking entrance -> aisles -> exit."""
    shoppers = [
        (300, lambda t: (300 + 260 * math.sin(t * 0.9), 640 - 300 * t)),          # to checkout
        (900, lambda t: (900 - 420 * t, 650 - 260 * math.sin(t * math.pi))),      # right aisle
        (640, lambda t: (640 + 180 * math.sin(t * 2.2), 660 - 380 * t)),          # centre wander
        (180, lambda t: (180 + 90 * t, 630 - 330 * math.sin(min(t * 1.4, 1) * math.pi / 2))),
        (1080, lambda t: (1080 - 160 * t, 640 - 200 * t)),                        # short visit
    ]
    tracker = Tracker()
    frames = []
    total = FPS * 12
    for f in range(total):
        t = f / total
        dets = []
        for i, (_, path) in enumerate(shoppers):
            start, end = i * 0.08, 0.75 + i * 0.05
            if start <= t <= end:
                local = (t - start) / (end - start)
                x, y = path(local)
                dets.append(Detection(x - 34, y - 170, x + 34, y, 0.92))
        tracks = tracker.update(dets)
        frames.append((f, list(tracks)))
    return tracker, frames


def floor_frame(tracks, title):
    img = np.full((H, W, 3), (23, 27, 34), dtype=np.uint8)
    zones = scale_zones(DEFAULT_ZONES_REL, W, H)
    zone_colors = {"entrance": (40, 60, 40), "left_aisle": (50, 45, 70),
                   "right_aisle": (50, 45, 70), "checkout": (70, 55, 30)}
    for name, (x1, y1, x2, y2) in zones.items():
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), zone_colors[name], -1)
        cv2.putText(img, name.replace("_", " ").upper(), (int(x1) + 14, int(y1) + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 210, 220), 2)
    line_y = int(0.65 * H)
    cv2.line(img, (0, line_y), (W, line_y), (88, 166, 255), 2)
    cv2.putText(img, "ENTRY / EXIT LINE", (16, line_y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (88, 166, 255), 2)
    return annotate(img, tracks, title)


def dashboard(summary, real_results) -> Path:
    from PIL import Image, ImageDraw, ImageFont
    def fnt(bold, size):
        try:
            return ImageFont.truetype(FONT if bold else FONT_R, size)
        except OSError:
            return ImageFont.load_default()
    img = Image.new("RGB", (1280, 720), (13, 17, 23))
    d = ImageDraw.Draw(img)
    d.text((48, 36), "RetailVision AI — footfall dashboard", font=fnt(True, 36), fill=(230, 237, 243))
    d.text((48, 88), "Tracking numbers: simulated shopper stream through the real tracker/analytics code",
           font=fnt(False, 19), fill=(139, 148, 158))
    cards = [("Unique visitors", summary["unique_visitors"]),
             ("Entries", summary["entries"]), ("Exits", summary["exits"]),
             ("Avg visit", f"{summary['avg_visit_s']}s")]
    for i, (label, value) in enumerate(cards):
        x = 48 + i * 300
        d.rounded_rectangle([x, 140, x + 272, 262], 14, fill=(22, 27, 34), outline=(48, 54, 61))
        d.text((x + 22, 160), label.upper(), font=fnt(False, 17), fill=(139, 148, 158))
        d.text((x + 22, 192), str(value), font=fnt(True, 46), fill=(88, 166, 255))
    d.text((48, 300), "Zone dwell", font=fnt(True, 26), fill=(230, 237, 243))
    y = 348
    for name, z in summary["zones"].items():
        d.text((48, y), f"{name:<14} {z['visitors']} visitors   {z['total_dwell_s']}s total   "
                        f"{z['avg_dwell_s']}s avg", font=fnt(False, 22), fill=(201, 209, 217))
        y += 38
    d.text((48, y + 14), "Real detector check (sample photos, CPU):", font=fnt(True, 22),
           fill=(230, 237, 243))
    y += 58
    for name, r in real_results.items():
        d.text((48, y), f"{name}: {r['people']} people, {r['latency_ms']:.0f} ms/frame",
               font=fnt(False, 21), fill=(201, 209, 217))
        y += 34
    path = OUT / "dashboard.png"
    img.save(path)
    return path


def main() -> int:
    OUT.mkdir(exist_ok=True)
    detector = PersonDetector(str(find_model()))
    real = {}
    for sample in sorted((ROOT / "assets" / "samples").glob("*.jpg")):
        image = cv2.imread(str(sample))
        result = analyse_image(detector, image)
        real[sample.name] = {"people": result["people"], "latency_ms": result["latency_ms"]}
        annotated = annotate(image, result["tracks"],
                             f"RetailVision AI | People: {result['people']} | "
                             f"{result['latency_ms']:.0f} ms/frame (CPU)")
        cv2.imwrite(str(OUT / f"annotated_{sample.stem}.jpg"), annotated)
        print(f"{sample.name}: {result['people']} people, {result['latency_ms']:.0f} ms")

    tracker, frames = simulated_stream()
    zones = scale_zones(DEFAULT_ZONES_REL, W, H)
    summary = summarise(tracker.all_tracks, FPS, 0.65 * H, zones)
    summary["note"] = "Simulated shopper stream through real tracker/analytics; see run_demo.py."
    summary["real_detector_check"] = real
    write_report(summary, str(OUT))
    (OUT / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary["insight"])

    heat = build_heatmap(tracker.all_tracks, W, H)
    base = floor_frame([], "RetailVision AI — footfall heatmap (simulated stream)")
    cv2.imwrite(str(OUT / "heatmap.jpg"), heatmap_overlay(base, heat))
    dash = dashboard(summary, real)

    frames_dir = OUT / "_frames"
    frames_dir.mkdir(exist_ok=True)
    n = 0
    for f_idx, tracks in frames[::5]:  # 5 fps sampling of the 12 s stream
        frame = floor_frame(tracks, f"RetailVision AI | tracking (simulated stream) | "
                                    f"visitors so far: {tracker.unique_visitors}")
        cv2.imwrite(str(frames_dir / f"f{n:04d}.png"), frame)
        n += 1
    for src in (OUT / "annotated_engineers_site.jpg", OUT / "heatmap.jpg"):
        im = cv2.imread(str(src))
        canvas = np.full((H, W, 3), (13, 17, 23), dtype=np.uint8)
        scale = min(W / im.shape[1], H / im.shape[0])
        resized = cv2.resize(im, (int(im.shape[1] * scale), int(im.shape[0] * scale)))
        y0, x0 = (H - resized.shape[0]) // 2, (W - resized.shape[1]) // 2
        canvas[y0:y0 + resized.shape[0], x0:x0 + resized.shape[1]] = resized
        for _ in range(10):
            cv2.imwrite(str(frames_dir / f"f{n:04d}.png"), canvas)
            n += 1
    out = OUT / "retailvision_demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-framerate", "5", "-i", str(frames_dir / "f%04d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "24", str(out)],
                   check=True, capture_output=True)
    for f in frames_dir.glob("*.png"):
        f.unlink()
    frames_dir.rmdir()
    for p in sorted(OUT.iterdir()):
        if p.is_file():
            print(f"  {p.name}: {p.stat().st_size / 1024:.0f} KB")
    print(f"dashboard: {dash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
