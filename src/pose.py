"""
pose.py — Pose estimation using MediaPipe

After detection tells us WHERE the fighters are, pose estimation tells us
HOW they're positioned — specifically the (x, y) coordinates of 17 body
keypoints (wrists, elbows, shoulders, hips, knees, etc.)

Why do we need keypoints for strike detection?
  A punch looks like: wrist moves fast toward opponent, elbow extends.
  A kick looks like:  knee rises, ankle extends outward.
  The keypoint sequence over ~8 frames is what our classifier will learn from.

MediaPipe vs YOLOv8-Pose?
  Both work. MediaPipe is slightly easier to set up and very well documented,
  which is why we use it here. You can swap in YOLOv8-Pose later if you want
  everything in one library.
"""

import cv2
import numpy as np
import mediapipe as mp


# MediaPipe provides named constants for each keypoint index.
# These are the ones we care most about for strike detection.
KEYPOINT_NAMES = {
    0:  "nose",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
}

# Skeleton lines to draw — pairs of keypoint indices to connect
SKELETON_CONNECTIONS = [
    (11, 13), (13, 15),  # Left arm: shoulder → elbow → wrist
    (12, 14), (14, 16),  # Right arm
    (11, 12),            # Shoulders
    (11, 23), (12, 24),  # Torso sides
    (23, 24),            # Hips
    (23, 25), (25, 27),  # Left leg
    (24, 26), (26, 28),  # Right leg
]


class PoseEstimator:
    """
    Wraps MediaPipe Pose to extract body keypoints from fighter crops.

    We run this on each fighter's bounding box crop (not the full frame)
    so MediaPipe focuses on one person at a time.

    Usage:
        estimator = PoseEstimator()
        keypoints = estimator.process_crop(fighter_crop)
        annotated_crop = estimator.draw(fighter_crop, keypoints)
    """

    def __init__(self, min_detection_confidence: float = 0.5):
        """
        Args:
            min_detection_confidence: How confident MediaPipe needs to be
                                      to report a keypoint. 0.5 is a safe default.
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

        # static_image_mode=False means MediaPipe uses temporal smoothing
        # across frames, which gives smoother keypoints on video.
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,           # 0=fast, 1=balanced, 2=accurate
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )

    def process_crop(self, crop: np.ndarray) -> dict | None:
        """
        Extract keypoints from a cropped image of a single fighter.

        Args:
            crop: Fighter bounding box region as a numpy array (BGR).

        Returns:
            Dict of keypoint data, or None if no pose was detected.

            {
              "keypoints": {
                15: {"x": 0.42, "y": 0.31, "z": -0.12, "visible": True},
                16: {"x": 0.58, "y": 0.29, "z": -0.10, "visible": True},
                ...
              },
              "raw_landmarks": <MediaPipe landmark object>
            }

            x, y are normalised 0-1 relative to crop size.
            z is depth (approximate — MediaPipe estimates this).
            visible means the keypoint was detected with enough confidence.
        """
        if crop is None or crop.size == 0:
            return None

        # MediaPipe expects RGB, OpenCV gives us BGR
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        if not results.pose_landmarks:
            return None

        keypoints = {}
        for idx in KEYPOINT_NAMES.keys():
            lm = results.pose_landmarks.landmark[idx]
            keypoints[idx] = {
                "x": round(lm.x, 4),
                "y": round(lm.y, 4),
                "z": round(lm.z, 4),
                "visible": lm.visibility > 0.5,
            }

        return {
            "keypoints": keypoints,
            "raw_landmarks": results.pose_landmarks,
        }

    def draw(self, crop: np.ndarray, pose_result: dict | None, color: tuple = (0, 255, 0)) -> np.ndarray:
        """
        Draw skeleton lines and keypoint dots onto a fighter crop.

        Args:
            crop:        The fighter's bounding box image.
            pose_result: Output from process_crop().
            color:       BGR color for the skeleton lines.

        Returns:
            Annotated copy of the crop.
        """
        annotated = crop.copy()
        if pose_result is None:
            return annotated

        h, w = crop.shape[:2]
        keypoints = pose_result["keypoints"]

        # Draw skeleton connections first (lines, under the dots)
        for (start_idx, end_idx) in SKELETON_CONNECTIONS:
            if start_idx in keypoints and end_idx in keypoints:
                kp_start = keypoints[start_idx]
                kp_end = keypoints[end_idx]

                # Only draw if both keypoints are visible
                if kp_start["visible"] and kp_end["visible"]:
                    pt1 = (int(kp_start["x"] * w), int(kp_start["y"] * h))
                    pt2 = (int(kp_end["x"] * w), int(kp_end["y"] * h))
                    cv2.line(annotated, pt1, pt2, color, thickness=2)

        # Draw keypoint dots on top
        for idx, kp in keypoints.items():
            if kp["visible"]:
                cx = int(kp["x"] * w)
                cy = int(kp["y"] * h)
                cv2.circle(annotated, (cx, cy), radius=4, color=color, thickness=-1)

        return annotated

    def get_feature_vector(self, pose_result: dict | None) -> np.ndarray:
        """
        Convert keypoints into a flat feature vector for the classifier.

        The classifier needs a fixed-size input, so we flatten all
        keypoint (x, y, z) values into a 1D array.

        Returns a vector of shape (N_KEYPOINTS * 3,) — zeros if no pose detected.
        This is what you'll feed into the LSTM/MLP in classify.py.
        """
        n_keypoints = len(KEYPOINT_NAMES)
        vector = np.zeros(n_keypoints * 3, dtype=np.float32)

        if pose_result is None:
            return vector

        for i, idx in enumerate(sorted(KEYPOINT_NAMES.keys())):
            if idx in pose_result["keypoints"]:
                kp = pose_result["keypoints"][idx]
                vector[i * 3]     = kp["x"]
                vector[i * 3 + 1] = kp["y"]
                vector[i * 3 + 2] = kp["z"]

        return vector

    def close(self):
        """Release MediaPipe resources."""
        self.pose.close()


def crop_fighter(frame: np.ndarray, bbox: list[int], padding: int = 20) -> np.ndarray:
    """
    Crop a fighter's bounding box region from a full frame.

    Args:
        frame:   Full video frame.
        bbox:    [x1, y1, x2, y2] bounding box.
        padding: Extra pixels to include around the box.
                 Helps MediaPipe detect keypoints near the edges.

    Returns:
        Cropped image of the fighter.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox

    # Add padding, clamped to frame boundaries
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    return frame[y1:y2, x1:x2]


# ── Quick test ───────────────────────────────────────────────────────────────
# python src/pose.py <image_path>
# Tests pose estimation on a single image (not video)
#
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/pose.py <path_to_image>")
        sys.exit(1)

    img_path = sys.argv[1]
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not load image: {img_path}")
        sys.exit(1)

    estimator = PoseEstimator()
    result = estimator.process_crop(img)

    if result:
        print(f"Detected {len(result['keypoints'])} keypoints")
        vec = estimator.get_feature_vector(result)
        print(f"Feature vector shape: {vec.shape}")
        annotated = estimator.draw(img, result)
        out_path = img_path.replace(".", "_pose.")
        cv2.imwrite(out_path, annotated)
        print(f"Saved annotated image: {out_path}")
    else:
        print("No pose detected in image.")

    estimator.close()
