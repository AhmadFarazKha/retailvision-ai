"""Retail analytics over tracks: entry/exit line, zones, dwell, heatmap."""
from __future__ import annotations

import numpy as np


def count_line_crossings(tracks: list, line_y: float,
                         entry_direction: str = "up") -> dict:
    """Count tracks whose foot point crosses a horizontal entry line.

    Default: shoppers enter from the bottom of the frame (entrance) and walk
    up into the store, so an upward crossing is an entry. Set
    entry_direction="down" for the opposite camera layout.
    """
    if entry_direction not in ("up", "down"):
        raise ValueError("entry_direction must be 'up' or 'down'")
    entries = exits = 0
    for track in tracks:
        ys = [h[4] for h in track.history]
        for prev, cur in zip(ys, ys[1:]):
            crossed_up = prev >= line_y > cur
            crossed_down = prev < line_y <= cur
            if crossed_up or crossed_down:
                is_entry = crossed_up if entry_direction == "up" else crossed_down
                entries += is_entry
                exits += not is_entry
    return {"entries": entries, "exits": exits, "net_inside": entries - exits}


def zone_dwell(tracks: list, zones: dict, fps: float) -> dict:
    """Seconds each track spent with its foot point inside each zone.

    zones: {name: (x1, y1, x2, y2)} in image coordinates (relative 0-1 values
    are scaled by frame size in the pipeline before calling this).
    """
    result = {}
    for name, (x1, y1, x2, y2) in zones.items():
        per_track = {}
        for track in tracks:
            frames = sum(1 for h in track.history if x1 <= h[3] <= x2 and y1 <= h[4] <= y2)
            if frames:
                per_track[track.track_id] = round(frames / fps, 2)
        total = round(sum(per_track.values()), 2)
        result[name] = {"total_dwell_s": total, "visitors": len(per_track),
                        "avg_dwell_s": round(total / len(per_track), 2) if per_track else 0.0,
                        "per_track_s": per_track}
    return result


def build_heatmap(tracks: list, width: int, height: int, radius: int = 28) -> np.ndarray:
    """Footfall heatmap (float32, normalised 0-1) from track foot points."""
    heat = np.zeros((height, width), dtype=np.float32)
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * (radius / 2) ** 2)).astype(np.float32)
    for track in tracks:
        for _, _, _, fx, fy in track.history:
            cx, cy = int(fx), int(fy)
            x1, x2 = max(0, cx - radius), min(width, cx + radius + 1)
            y1, y2 = max(0, cy - radius), min(height, cy + radius + 1)
            if x2 <= x1 or y2 <= y1:
                continue
            heat[y1:y2, x1:x2] += kernel[y1 - cy + radius:y2 - cy + radius,
                                          x1 - cx + radius:x2 - cx + radius]
    peak = heat.max()
    return heat / peak if peak > 0 else heat


def summarise(tracks: list, fps: float, line_y: float, zones: dict) -> dict:
    crossings = count_line_crossings(tracks, line_y)
    dwell = zone_dwell(tracks, zones, fps)
    durations = [len(t.history) / fps for t in tracks]
    busiest = max(dwell, key=lambda z: dwell[z]["total_dwell_s"], default=None)
    return {
        "unique_visitors": len(tracks),
        **crossings,
        "avg_visit_s": round(sum(durations) / len(durations), 2) if durations else 0.0,
        "zones": dwell,
        "busiest_zone": busiest,
        "insight": (f"{len(tracks)} unique visitors, {crossings['entries']} entries / "
                    f"{crossings['exits']} exits. "
                    + (f"'{busiest}' held attention longest "
                       f"({dwell[busiest]['total_dwell_s']}s total dwell, "
                       f"{dwell[busiest]['avg_dwell_s']}s average)."
                       if busiest and dwell[busiest]["total_dwell_s"] else
                       "No zone dwell recorded.")),
    }
