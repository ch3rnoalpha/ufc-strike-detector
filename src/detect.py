"""
detect.py — Fighter detection and tracking

This module handles two jobs:
  1. DETECTION  — find bounding boxes around people in each frame (YOLOv8)
  2. TRACKING   — assign consistent IDs so Fighter A stays Fighter A
                  across the whole clip, even when they move around (ByteTrack)

Why do we need tracking?
  Without it, the model sees two anonymous people each frame.
  With it, it knows "this is Fighter #1, that is Fighter #2" consistently,
  which lets us count strikes per fighter.

Note: We start with the base YOLOv8 "person" detector here.
Later, you'll fine-tune this on UFC-specific data (crouching fighters,
close-range grappling, etc.) — but this gets you running fast.
"""

import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path


# We'll use these colors to draw each fighter's bounding box
# Fighter 0 = blue, Fighter 1 = red, others = green
FIGHTER_COLORS = {
    0: (255, 80, 80),    # Blue  (BGR format for OpenCV)
    1: (80, 80, 255),    # Red
}
DEFAULT_COLOR = (80, 200, 80)  # Green for any extras


class FighterDetector:
    """
    Wraps YOLOv8 + ByteTrack to detect and track fighters across video frames.

    Usage:
        detector = FighterDetector()
        results = detector.process_frame(frame)
        annotated = detector.draw(frame, results)
    """

    def __init__(self, model_path: str = "yolov8n.pt", confidence: float = 0.2):
        """
        Args:
            model_path:  Which YOLOv8 model to use.
                         "yolov8n.pt" = nano (fastest, less accurate) — good for starting out
                         "yolov8s.pt" = small (better accuracy, still fast)
                         "yolov8m.pt" = medium (more accurate, slower)
                         Later you'll replace this with your fine-tuned weights.
            confidence:  Minimum confidence score to count a detection.
                         0.4 = only keep detections the model is 40%+ sure about.
                         Lower = more detections but more false positives.
        """
        print(f"Loading YOLO model: {model_path}")
        self.model = YOLO(model_path)
        self.confidence = confidence

        # We only care about "person" detections (class 0 in COCO dataset)
        self.person_class_id = 0

        print("FighterDetector ready.")

    def process_frame(self, frame: np.ndarray) -> list[dict]:
        """
        Run detection + tracking on a single frame.

        Args:
            frame: A single video frame as a numpy array (H x W x 3, BGR).
                   This is what cv2.read() gives you directly.

        Returns:
            List of dicts, one per detected fighter:
            [
              {
                "track_id": 1,          # consistent ID across frames
                "bbox": [x1, y1, x2, y2],  # bounding box corners
                "confidence": 0.87,     # how sure the model is
              },
              ...
            ]
        """
        # Run YOLO with ByteTrack tracking enabled
        # persist=True tells YOLO to remember track IDs between frames
        results = self.model.track(
            frame,
            persist=True,
            conf=self.confidence,
            classes=[self.person_class_id],
            tracker="bytetrack.yaml",
            verbose=False,
        )

        detections = []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            if box.id is None:
                continue

            track_id = int(box.id.item())
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = [int(x1), int(y1), int(x2), int(y2)]

            # Calculate box area — larger = closer to camera = more likely a fighter
            area = (x2 - x1) * (y2 - y1)

            detections.append({
                "track_id": track_id,
                "bbox": bbox,
                "confidence": round(confidence, 3),
                "area": area,
            })

        # Keep only the 2 largest boxes — fighters are closest to camera
        detections.sort(key=lambda d: d["area"], reverse=True)
        detections = detections[:2]

        # Re-sort by track_id for consistent Fighter 1 / Fighter 2 labelling
        detections.sort(key=lambda d: d["track_id"])
        return detections

    def draw(self, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
        """
        Draw bounding boxes and fighter labels onto a frame.

        Args:
            frame:       The original video frame.
            detections:  Output from process_frame().

        Returns:
            A new frame with annotations drawn on it.
        """
        annotated = frame.copy()

        for i, det in enumerate(detections):
            x1, y1, x2, y2 = det["bbox"]
            track_id = det["track_id"]
            conf = det["confidence"]

            # Assign color based on position in detection list
            color = FIGHTER_COLORS.get(i, DEFAULT_COLOR)

            # Draw bounding box rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness=2)

            # Label: "Fighter 1  87%"
            label = f"Fighter {i + 1}  {conf:.0%}"
            label_y = max(y1 - 10, 20)  # don't draw above top of frame
            cv2.putText(
                annotated, label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                fontScale=0.6,
                color=color,
                thickness=2,
            )

        return annotated


def process_video(
    video_path: str,
    output_path: str,
    model_path: str = "yolov8n.pt",
    sample_fps: int = 12,
) -> None:
    """
    Run detection + tracking on a full video and save the annotated output.

    This is a convenience function that wires together:
      VideoCapture → FighterDetector → annotated frames → VideoWriter

    Args:
        video_path:   Input video file.
        output_path:  Where to save the annotated output video.
        model_path:   YOLOv8 weights to use.
        sample_fps:   Process this many frames per second (12 is fine).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_interval = max(1, round(native_fps / sample_fps))

    # Set up video writer to save annotated output
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, sample_fps, (width, height))

    detector = FighterDetector(model_path)

    frame_index = 0
    processed = 0

    print(f"Processing video: {video_path}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % frame_interval == 0:
            detections = detector.process_frame(frame)
            annotated = detector.draw(frame, detections)
            writer.write(annotated)
            processed += 1

            if processed % 50 == 0:
                print(f"  Processed {processed} frames...")

        frame_index += 1

    cap.release()
    writer.release()
    print(f"Done! Annotated video saved to: {output_path}")


# ── Quick test ───────────────────────────────────────────────────────────────
# python src/detect.py data/raw/test_clip.mp4
#
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/detect.py <path_to_video>")
        sys.exit(1)

    video = sys.argv[1]
    out = video.replace("raw", "processed").replace(".mp4", "_detected.mp4")
    process_video(video, out)
