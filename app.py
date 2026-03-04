"""
app.py — Gradio web interface

This is the user-facing app. Users upload a video clip, click Run,
and get back an annotated video + strike statistics.

Run locally with:
    python app.py

Deploy to Hugging Face Spaces by pushing this repo — Spaces will
detect app.py and launch it automatically.
"""

import cv2
import gradio as gr
import numpy as np
import tempfile
import os

from src.ingest import get_video_info
from src.detect import FighterDetector
from src.pose import PoseEstimator, crop_fighter
from src.stats import StatsTracker


# ── Pipeline ─────────────────────────────────────────────────────────────────

def run_pipeline(video_path: str) -> tuple[str, str]:
    """
    Main pipeline: video in → annotated video + stats out.

    This wires together all our modules in order:
      1. Validate input
      2. Extract frames (via VideoCapture)
      3. Detect + track fighters per frame
      4. Estimate pose per fighter
      5. [Placeholder] Classify strikes  ← you'll add this in Phase 3
      6. Accumulate stats
      7. Write annotated output video
      8. Return paths to output video + stats text

    Args:
        video_path: Temporary path Gradio gives us for the uploaded file.

    Returns:
        (annotated_video_path, stats_text)
    """
    if video_path is None:
        return None, "Please upload a video to get started."

    # Validate the video
    try:
        info = get_video_info(video_path)
    except ValueError as e:
        return None, f"Error reading video: {e}"

    if info["duration_seconds"] > 120:
        return None, "Please upload a clip under 2 minutes for now (longer clips coming soon)."

    print(f"\nProcessing: {info}")

    # Set up modules
    detector  = FighterDetector(model_path="yolov8n.pt", confidence=0.4)
    estimator = PoseEstimator()
    tracker   = StatsTracker(fps=12.0)

    # Set up video reader + writer
    cap = cv2.VideoCapture(video_path)
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    sample_fps     = 12
    frame_interval = max(1, round(native_fps / sample_fps))

    # Write output to a temp file
    tmp_out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp_out.name
    tmp_out.close()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, sample_fps, (width, height))

    frame_index   = 0
    sampled_index = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % frame_interval == 0:
            # Step 1: Detect fighters
            detections = detector.process_frame(frame)

            # Step 2: Pose estimation + (placeholder) strike classification
            annotated = frame.copy()
            for i, det in enumerate(detections[:2]):  # only process up to 2 fighters
                crop = crop_fighter(frame, det["bbox"])
                pose = estimator.process_crop(crop)

                # ── STRIKE CLASSIFICATION GOES HERE (Phase 3) ──────────────
                # For now we just draw the skeleton to verify pose is working.
                # In Phase 3 you'll feed pose keypoints into an LSTM and get:
                #   strike_type, confidence = classifier.predict(pose_sequence)
                #   tracker.log_strike(sampled_index, i, strike_type, confidence)
                # ───────────────────────────────────────────────────────────

            # Draw detections on the full frame
            annotated = detector.draw(frame, detections)
            writer.write(annotated)
            sampled_index += 1

        frame_index += 1

    cap.release()
    writer.release()
    estimator.close()

    # Format stats for display
    summary  = tracker.get_summary()
    stats_md = format_stats(summary)

    return out_path, stats_md


def format_stats(summary: dict) -> str:
    """
    Turn the stats dict into a readable markdown string for the Gradio UI.
    """
    if summary["total_strikes"] == 0:
        return "**No strikes detected yet.**\n\nStrike classification coming in Phase 3!"

    lines = [
        f"## Strike Summary",
        f"**Total strikes detected:** {summary['total_strikes']}",
        f"**Duration:** {summary['duration_sec']}s",
        "",
    ]

    for fid, fdata in summary["fighters"].items():
        lines.append(f"### {fdata['name']}")
        lines.append(f"- Total: **{fdata['total_strikes']}** ({fdata['strike_rate_per_min']}/min)")
        for stype, count in fdata["by_type"].items():
            lines.append(f"  - {stype.capitalize()}: {count}")
        lines.append("")

    return "\n".join(lines)


# ── Gradio UI ─────────────────────────────────────────────────────────────────

def build_ui():
    with gr.Blocks(title="UFC Strike Detector", theme=gr.themes.Monochrome()) as app:

        gr.Markdown("""
        # 🥊 UFC Strike Detector
        Upload a short fight clip to detect and track fighters.
        Strike classification is coming in Phase 3 — right now you'll see
        fighter detection and tracking in action.
        """)

        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="Upload Fight Clip")
                run_btn     = gr.Button("▶ Analyse", variant="primary")

                gr.Markdown("""
                **Tips:**
                - Clips under 60s work best
                - Clear camera angle recommended
                - Sparring or local fight footage works well
                """)

            with gr.Column():
                video_output = gr.Video(label="Annotated Output")
                stats_output = gr.Markdown(label="Strike Stats")

        run_btn.click(
            fn=run_pipeline,
            inputs=[video_input],
            outputs=[video_output, stats_output],
        )

        gr.Markdown("""
        ---
        Built with YOLOv8 + ByteTrack + MediaPipe.
        [View on GitHub](#) | Phase 1 of 4
        """)

    return app


if __name__ == "__main__":
    ui = build_ui()
    # share=True gives you a temporary public URL for testing
    ui.launch(share=False, debug=True)
