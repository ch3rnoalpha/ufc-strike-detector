# 🥊 UFC Strike Detector

A computer vision pipeline that detects and tracks fighters in MMA footage,
classifies strike types, and produces per-fighter statistics.

> **Status:** Phase 1 (detection + tracking) — strike classification coming in Phase 3.

---

## Demo

*(Add a GIF of the annotated output here once you have one — this is the most important part of the README)*

---

## Features

- ✅ Fighter detection and tracking across frames (YOLOv8 + ByteTrack)
- ✅ Body pose estimation (MediaPipe)
- ✅ Per-fighter strike statistics
- 🔄 Strike type classification — jab, cross, hook, kick, knee (in progress)
- 🔄 Round-by-round breakdown
- 🔄 Heatmap of strike landing zones

---

## Tech Stack

| Component | Library |
|---|---|
| Object detection | YOLOv8 (Ultralytics) |
| Multi-object tracking | ByteTrack |
| Pose estimation | MediaPipe |
| Strike classifier | PyTorch (LSTM) |
| Video processing | OpenCV |
| Web UI | Gradio |
| Hosting | Hugging Face Spaces |

---

## Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/ufc-strike-detector
cd ufc-strike-detector
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app
```bash
python app.py
```
Open `http://localhost:7860` in your browser, upload a clip, and hit Analyse.

### 4. Test individual modules
```bash
# Test frame extraction
python src/ingest.py data/raw/your_clip.mp4

# Test detection only
python src/detect.py data/raw/your_clip.mp4

# Test pose on a single image
python src/pose.py data/frames/frame_0001.jpg
```

---

## Project Structure

```
ufc-strike-detector/
├── data/
│   ├── raw/          # input video clips
│   ├── frames/       # extracted frames
│   └── labels/       # Roboflow annotation exports
├── models/
│   ├── detector/     # fine-tuned YOLOv8 weights
│   └── classifier/   # LSTM strike classifier weights
├── src/
│   ├── ingest.py     # video → frames
│   ├── detect.py     # YOLO + ByteTrack
│   ├── pose.py       # MediaPipe keypoints
│   ├── classify.py   # strike classification (Phase 3)
│   ├── stats.py      # strike statistics
│   └── visualize.py  # heatmaps (Phase 4)
├── app.py            # Gradio UI
├── train.py          # model training (Phase 2)
└── requirements.txt
```

---

## Roadmap

- [x] Phase 1 — Detection + tracking pipeline
- [ ] Phase 2 — Custom dataset labeling + YOLOv8 fine-tuning
- [ ] Phase 3 — LSTM strike classifier
- [ ] Phase 4 — Strike heatmaps + highlight clip generator

---

## Contributing

Contributions welcome — especially from the MMA community!
If you have labelled sparring footage or want to help test,
open an issue or reach out.

---

## Notes on UFC Footage

This tool is designed for **sparring clips, local fight footage, and publicly
available non-broadcast content.** Do not upload UFC broadcast footage —
it is copyrighted by the UFC/Endeavor.

---

## License

MIT
