# RetailVision AI — People Counting, Tracking & Footfall Analytics

Turn store/CCTV video into business numbers: **unique visitors, entries and
exits, zone dwell time, footfall heatmap and an automatic insight report** —
with a CPU-friendly YOLO ONNX person detector, a dependency-free multi-object
tracker, and OpenCV. No PyTorch required.

Built by **Ahmad Faraz Khan** (AI Engineer — Computer Vision, Machine
Learning, Generative AI), part of a daily build-in-public AI project series.

![Dashboard](outputs/dashboard.png)

## What it does

- **Detect** people per frame (YOLO-family ONNX via ONNX Runtime, letterbox
  decode + class-aware NMS written from scratch)
- **Track** identities across frames (IoU + centroid association, track
  ageing, per-track foot-point history)
- **Count** entries/exits at a configurable entry line (direction aware)
- **Measure** dwell time per zone (entrance, aisles, checkout — configurable)
- **Visualise** a footfall heatmap over the scene
- **Report** JSON + Markdown with a plain-English insight line

![Annotated detection](outputs/annotated_workers_roof.jpg)
![Footfall heatmap](outputs/heatmap.jpg)

Demo video: [`outputs/retailvision_demo.mp4`](outputs/retailvision_demo.mp4)
(tracking stream + real annotated detection + heatmap).

## Verified results (this repo, CPU)

Real detector on the bundled sample photos (Pexels, see
`assets/samples/SOURCES.md`), 640×640 input, shared cloud CPU:

| Photo | People found | Latency |
|---|---|---|
| `engineers_site.jpg` | 2 | ~200–400 ms/frame |
| `workers_roof.jpg` | 8 | ~300–500 ms/frame |

Tracking/analytics verified on a **simulated shopper stream** (5 shoppers,
12 s, clearly labeled in the demo — synthetic paths through the real tracker
and analytics code, not camera footage): 5 unique visitors, 5 entries /
1 exit, entrance zone 22.12 s total dwell. Point the CLI at real store video
for production numbers; see [`outputs/report.json`](outputs/report.json).

## Architecture

```mermaid
flowchart LR
    A[Store video / image] --> B[YOLO ONNX person detector<br/>ONNX Runtime CPU]
    B --> C[Multi-object tracker<br/>IoU + centroid, ageing]
    C --> D[Entry/exit line counting]
    C --> E[Zone dwell time]
    C --> F[Footfall heatmap]
    D --> G[Report JSON/Markdown<br/>+ insight line]
    E --> G
    F --> G
```

## Quick start

### Windows (PowerShell)

```powershell
git clone https://github.com/AhmadFarazKha/retailvision-ai.git
cd retailvision-ai
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts\download_model.py
$env:PYTHONPATH = "src"
python -m retailvision assets\samples\workers_roof.jpg --out-dir outputs\run
python -m retailvision your_store_video.mp4 --frame-stride 2 --out-dir outputs\run
```

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/retailvision-ai.git
cd retailvision-ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_model.py
PYTHONPATH=src python -m retailvision assets/samples/workers_roof.jpg --out-dir outputs/run
PYTHONPATH=src python -m retailvision your_store_video.mp4 --frame-stride 2 --out-dir outputs/run
python scripts/run_demo.py   # regenerates outputs/ demo assets
```

Image mode writes an annotated image + `report.json`. Video mode writes
`heatmap.jpg`, `report.json` and `report.md`. Zones, entry line, confidence
and model are configurable (`config.yaml`, CLI flags).

## Model notes & swapping

Default weights (downloaded, never committed):
`constructelligence/construction-site-safety-hazards` v0.3, a YOLOv8s ONNX
model used here for its **Person** class (index 0; person mAP@50 0.908 on its
held-out set). For a pure retail deployment, swap in any COCO YOLO ONNX export
(person = class 0) — e.g. a YOLO11n export for higher FPS:

```bash
PYTHONPATH=src python -m retailvision store.mp4 --model models/yolo11n.onnx --person-class-id 0
```

## Tests

```bash
pip install pytest
python -m pytest tests -q   # 7 passed
```

Coverage: YOLO decode/NMS/class filtering, tracker identity persistence and
ageing, entry/exit direction logic, zone dwell, summary insight, heatmap
normalisation/peak, zone scaling.

## Limitations (honest)

- CPU latency above is on a shared cloud host; a nano model or `--frame-stride`
  gives real-time rates, a GPU gives much more headroom.
- The tracker is IoU/centroid association — strong for fixed cameras, weaker
  under heavy occlusion than appearance-based trackers (DeepSORT etc.).
- Bundled demo tracking numbers come from a labeled simulated stream; the
  detector numbers are real. No accuracy claim is made beyond the model
  card's held-out metrics.
- Zones/line are image-plane regions; floor-plane calibration (homography)
  is on the roadmap for multi-camera stores.

## Roadmap

- COCO YOLO11n default + FPS benchmark table, ByteTrack two-stage association
- Homography floor-plane mapping, multi-camera visitor stitching
- Live RTSP mode with rolling hourly reports, Streamlit dashboard

## Credits & licenses

- This code: **AGPL-3.0** (see `LICENSE`), © 2026 Ahmad Faraz Khan — AGPL
  because the default model weights are AGPL-3.0 (Ultralytics YOLO lineage);
  training data CC BY 4.0. Model card:
  https://huggingface.co/constructelligence/construction-site-safety-hazards
- Sample photos: Pexels License, credited in `assets/samples/SOURCES.md`.
- Keywords: Computer Vision, Object Detection, Multi-Object Tracking,
  People Counting, Video Analytics, Retail Analytics, YOLO, OpenCV,
  ONNX Runtime, Edge AI, Python.
