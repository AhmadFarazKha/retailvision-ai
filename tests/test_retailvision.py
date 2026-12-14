import numpy as np

from retailvision.analytics import build_heatmap, count_line_crossings, summarise, zone_dwell
from retailvision.detector import Detection, decode_persons
from retailvision.pipeline import DEFAULT_ZONES_REL, scale_zones
from retailvision.tracker import Tracker


def det(x, y, w=60, h=160, conf=0.9):
    return Detection(x, y, x + w, y + h, conf)


def test_decode_persons_filters_class_and_confidence():
    # (1, 4+3 classes, anchors): person=0, other classes ignored
    out = np.zeros((1, 7, 3), dtype=np.float32)
    out[0, :, 0] = [320, 320, 80, 200, 0.9, 0.1, 0.1]    # person, kept
    out[0, :, 1] = [100, 100, 50, 50, 0.2, 0.95, 0.1]    # low person conf
    out[0, :, 2] = [322, 322, 80, 200, 0.85, 0.1, 0.1]   # duplicate -> NMS
    people = decode_persons(out, 640, 640, person_class_id=0, conf_threshold=0.35)
    assert len(people) == 1
    assert abs(people[0].confidence - 0.9) < 1e-6


def test_tracker_keeps_identity_across_frames():
    tracker = Tracker()
    for step in range(10):
        tracks = tracker.update([det(100 + step * 8, 200), det(500 - step * 5, 220)])
    assert tracker.unique_visitors == 2
    assert sorted(t.track_id for t in tracks) == [1, 2]
    assert all(t.hits == 10 for t in tracks)


def test_tracker_ages_out_lost_tracks():
    tracker = Tracker(max_age=3)
    tracker.update([det(100, 200)])
    for _ in range(5):
        tracker.update([])
    assert tracker.unique_visitors == 1
    assert len(tracker.finished) == 1 and tracker.tracks == []


def _walk(tracker, x, y_from, y_to, steps=12):
    for i in range(steps):
        y = y_from + (y_to - y_from) * i / (steps - 1)
        tracker.update([det(x, y)])


def test_line_crossings_entry_and_exit():
    tracker = Tracker()
    _walk(tracker, 200, 500, 100)          # foot crosses y=400 upward = entry
    crossings = count_line_crossings(tracker.all_tracks, line_y=400)
    assert crossings == {"entries": 1, "exits": 0, "net_inside": 1}
    flipped = count_line_crossings(tracker.all_tracks, line_y=400,
                                   entry_direction="down")
    assert flipped == {"entries": 0, "exits": 1, "net_inside": -1}


def test_zone_dwell_and_summary():
    tracker = Tracker()
    _walk(tracker, 100, 300, 320, steps=25)  # stays in left zone, 1s at 25fps
    zones = {"left": (0, 0, 300, 600), "right": (300, 0, 640, 600)}
    dwell = zone_dwell(tracker.all_tracks, zones, fps=25)
    assert dwell["left"]["visitors"] == 1
    assert dwell["left"]["total_dwell_s"] == 1.0
    assert dwell["right"]["visitors"] == 0
    summary = summarise(tracker.all_tracks, fps=25, line_y=550, zones=zones)
    assert summary["unique_visitors"] == 1
    assert summary["busiest_zone"] == "left"
    assert "unique visitors" in summary["insight"]


def test_heatmap_normalised_and_peaks_at_footfall():
    tracker = Tracker()
    _walk(tracker, 300, 300, 310, steps=20)
    heat = build_heatmap(tracker.all_tracks, 640, 640)
    assert heat.shape == (640, 640)
    assert heat.max() == 1.0
    peak_y, peak_x = np.unravel_index(heat.argmax(), heat.shape)
    assert abs(peak_x - 330) < 40 and peak_y > 400  # near foot point


def test_scale_zones():
    zones = scale_zones(DEFAULT_ZONES_REL, 1000, 800)
    assert zones["entrance"] == (0.0, 520.0, 1000.0, 800.0)
