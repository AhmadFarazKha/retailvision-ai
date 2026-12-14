"""Lightweight multi-object tracker: IoU + centroid association.

A dependency-free ByteTrack-style associator: greedy matching by IoU with a
centroid-distance fallback, track ageing, and per-track history for dwell
time and line-crossing analytics. Runs in microseconds per frame on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .detector import Detection, _iou


@dataclass
class Track:
    track_id: int
    detection: Detection
    age: int = 0                 # frames since last matched
    hits: int = 1
    history: list = field(default_factory=list)  # (frame_idx, cx, cy, foot_x, foot_y)

    @property
    def center(self) -> tuple:
        return self.detection.center


class Tracker:
    def __init__(self, iou_threshold: float = 0.25, max_age: int = 15,
                 max_centroid_dist: float = 90.0):
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.max_centroid_dist = max_centroid_dist
        self.tracks: list = []
        self.finished: list = []
        self._next_id = 1
        self.frame_idx = 0

    def _match_score(self, track: Track, det: Detection) -> float:
        iou = _iou((track.detection.x1, track.detection.y1,
                    track.detection.x2, track.detection.y2),
                   (det.x1, det.y1, det.x2, det.y2))
        if iou >= self.iou_threshold:
            return iou
        (ax, ay), (bx, by) = track.center, det.center
        dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
        if dist <= self.max_centroid_dist:
            return 0.1 * (1 - dist / self.max_centroid_dist)
        return 0.0

    def update(self, detections: list) -> list:
        """Advance one frame; returns currently active tracks."""
        self.frame_idx += 1
        pairs = []
        for ti, track in enumerate(self.tracks):
            for di, det in enumerate(detections):
                score = self._match_score(track, det)
                if score > 0:
                    pairs.append((score, ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            track = self.tracks[ti]
            track.detection = detections[di]
            track.age = 0
            track.hits += 1
            cx, cy = detections[di].center
            fx, fy = detections[di].foot
            track.history.append((self.frame_idx, cx, cy, fx, fy))
        survivors = []
        for ti, track in enumerate(self.tracks):
            if ti not in used_t:
                track.age += 1
                if track.age > self.max_age:
                    self.finished.append(track)
                    continue
            survivors.append(track)
        self.tracks = survivors
        for di, det in enumerate(detections):
            if di not in used_d:
                cx, cy = det.center
                fx, fy = det.foot
                self.tracks.append(Track(
                    track_id=self._next_id, detection=det,
                    history=[(self.frame_idx, cx, cy, fx, fy)]))
                self._next_id += 1
        return list(self.tracks)

    @property
    def all_tracks(self) -> list:
        return self.finished + self.tracks

    @property
    def unique_visitors(self) -> int:
        return len(self.all_tracks)
