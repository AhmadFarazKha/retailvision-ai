"""End-to-end pipeline: image/video -> detections -> tracks -> analytics."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .analytics import build_heatmap, summarise
from .tracker import Tracker

DEFAULT_ZONES_REL = {  # relative (x1, y1, x2, y2); scaled to frame size
    "entrance": (0.0, 0.65, 1.0, 1.0),
    "left_aisle": (0.0, 0.25, 0.4, 0.65),
    "right_aisle": (0.6, 0.25, 1.0, 0.65),
    "checkout": (0.4, 0.25, 0.6, 0.65),
}


def scale_zones(zones_rel: dict, width: int, height: int) -> dict:
    return {name: (x1 * width, y1 * height, x2 * width, y2 * height)
            for name, (x1, y1, x2, y2) in zones_rel.items()}


def annotate(image_bgr, tracks: list, title: str = ""):
    import cv2
    out = image_bgr.copy()
    colors = [(88, 166, 255), (63, 185, 80), (210, 153, 34), (188, 140, 255),
              (255, 123, 114), (121, 192, 255)]
    for track in tracks:
        d = track.detection
        color = colors[(track.track_id - 1) % len(colors)]
        cv2.rectangle(out, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), color, 3)
        label = f"ID {track.track_id}  {d.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(out, (int(d.x1), int(d.y1) - th - 10),
                      (int(d.x1) + tw + 8, int(d.y1)), color, -1)
        cv2.putText(out, label, (int(d.x1) + 4, int(d.y1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        pts = [(int(h[3]), int(h[4])) for h in track.history]
        for a, b in zip(pts, pts[1:]):
            cv2.line(out, a, b, color, 2)
    if title:
        cv2.rectangle(out, (0, 0), (out.shape[1], 46), (13, 17, 23), -1)
        cv2.putText(out, title, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (230, 237, 243), 2)
    return out


def heatmap_overlay(image_bgr, heat) -> object:
    import cv2
    import numpy as np
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (heat * 0.65)[..., None]
    return (image_bgr * (1 - alpha) + colored * alpha).astype(np.uint8)


def analyse_image(detector, image_bgr) -> dict:
    """Single-frame people count (no tracking history)."""
    start = time.perf_counter()
    detections = detector.detect(image_bgr)
    ms = (time.perf_counter() - start) * 1000
    tracker = Tracker()
    tracks = tracker.update(detections)
    return {"people": len(detections), "latency_ms": round(ms, 1),
            "detections": [d.to_dict() for d in detections], "tracks": tracks}


def analyse_video(detector, video_path: str, fps_fallback: float = 25.0,
                  frame_stride: int = 1, zones_rel: dict = None,
                  line_y_rel: float = 0.65) -> dict:
    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or fps_fallback
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracker = Tracker()
    frames = 0
    latencies = []
    last_frame = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        if frames % frame_stride:
            continue
        start = time.perf_counter()
        detections = detector.detect(frame)
        latencies.append((time.perf_counter() - start) * 1000)
        tracker.update(detections)
        last_frame = frame
    cap.release()
    zones = scale_zones(zones_rel or DEFAULT_ZONES_REL, width, height)
    summary = summarise(tracker.all_tracks, fps / frame_stride,
                        line_y_rel * height, zones)
    summary.update({"frames": frames, "fps": fps, "width": width, "height": height,
                    "mean_latency_ms": round(sum(latencies) / len(latencies), 1)
                    if latencies else 0.0})
    return {"summary": summary, "tracks": tracker.all_tracks,
            "last_frame": last_frame, "width": width, "height": height}


def write_report(summary: dict, out_dir: str) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# RetailVision AI — footfall report", "",
             f"- Unique visitors: **{summary.get('unique_visitors', 0)}**",
             f"- Entries / exits: **{summary.get('entries', 0)} / {summary.get('exits', 0)}**",
             f"- Average visit: **{summary.get('avg_visit_s', 0)}s**",
             f"- Insight: {summary.get('insight', '')}", "", "## Zones", ""]
    for name, z in summary.get("zones", {}).items():
        lines.append(f"- {name}: {z['visitors']} visitors, {z['total_dwell_s']}s total "
                     f"dwell, {z['avg_dwell_s']}s average")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": str(out / "report.json"), "md": str(out / "report.md")}
