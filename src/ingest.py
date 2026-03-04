"""
ingest.py — Video ingestion and frame extraction

This is the first step in the pipeline. We take a raw video file,
sample it at a sensible FPS, and save individual frames as images
that the rest of the pipeline can work with.

Why sample frames instead of processing every frame?
  - A 30fps video has 1800 frames per minute. That's slow and redundant.
  - Strikes happen over ~8-12 frames. Sampling at 12fps still captures them.
  - Fewer frames = faster processing = better user experience in the app.
"""

import cv2
import os
from pathlib import Path


def extract_frames(
    video_path: str,
    output_dir: str,
    sample_fps: int = 12,
    max_frames: int = 500,
) -> list[str]:
    """
    Extract frames from a video file at a given FPS rate.

    Args:
        video_path:  Path to the input video file (.mp4, .mov, etc.)
        output_dir:  Folder where extracted frame images will be saved.
        sample_fps:  How many frames per second to extract.
                     12 is a good default — fast enough to catch strikes,
                     slow enough to keep processing manageable.
        max_frames:  Safety cap so huge videos don't explode memory.

    Returns:
        List of file paths to the saved frame images.

    Example:
        frames = extract_frames("clip.mp4", "data/frames/clip1")
        # → ["data/frames/clip1/frame_0000.jpg", "frame_0001.jpg", ...]
    """
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    # Get the video's native FPS so we know how often to sample
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    if native_fps == 0:
        raise ValueError("Could not read FPS from video. File may be corrupted.")

    # How many native frames to skip between each sample
    # e.g. native=30fps, sample=12fps → take every 2.5th frame
    frame_interval = max(1, round(native_fps / sample_fps))

    # Make sure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    saved_paths = []
    frame_index = 0   # counts every frame we read
    saved_count = 0   # counts only the frames we actually save

    print(f"Video FPS: {native_fps:.1f} | Sampling every {frame_interval} frames (~{sample_fps}fps)")

    while True:
        ret, frame = cap.read()

        # ret=False means we've hit the end of the video
        if not ret:
            break

        # Only save this frame if it falls on our sample interval
        if frame_index % frame_interval == 0:
            frame_filename = os.path.join(output_dir, f"frame_{saved_count:04d}.jpg")
            cv2.imwrite(frame_filename, frame)
            saved_paths.append(frame_filename)
            saved_count += 1

            # Don't process more than max_frames (safety valve)
            if saved_count >= max_frames:
                print(f"Reached max_frames limit ({max_frames}). Stopping early.")
                break

        frame_index += 1

    cap.release()
    print(f"Extracted {saved_count} frames → {output_dir}")
    return saved_paths


def get_video_info(video_path: str) -> dict:
    """
    Quick helper to inspect a video file before processing it.
    Useful for debugging or showing info in the UI.

    Returns a dict with fps, frame count, duration, and resolution.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_seconds = total_frames / fps if fps > 0 else 0

    cap.release()

    return {
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "duration_seconds": round(duration_seconds, 2),
        "resolution": f"{width}x{height}",
    }


# ── Quick test ───────────────────────────────────────────────────────────────
# Run this file directly to test on a sample video:
#   python src/ingest.py
#
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/ingest.py <path_to_video>")
        print("Example: python src/ingest.py data/raw/test_clip.mp4")
        sys.exit(1)

    video = sys.argv[1]

    # Print video info first
    info = get_video_info(video)
    print("\nVideo Info:")
    for k, v in info.items():
        print(f"  {k}: {v}")

    # Extract frames
    clip_name = Path(video).stem
    out_dir = f"data/frames/{clip_name}"
    frames = extract_frames(video, out_dir, sample_fps=12)
    print(f"\nDone! {len(frames)} frames saved to: {out_dir}")
