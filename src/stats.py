"""
stats.py — Strike statistics tracker

This module accumulates strike events as the pipeline processes frames,
and produces clean per-fighter summaries and per-round breakdowns.

Think of it as a scoreboard that updates in real time as the video plays.
"""

from dataclasses import dataclass, field
from collections import defaultdict
import json


# Strike types our classifier will eventually detect.
# "none" means no strike is happening in this frame.
STRIKE_TYPES = ["jab", "cross", "hook", "kick", "knee", "none"]


@dataclass
class StrikeEvent:
    """
    Represents a single detected strike.

    We store enough info to reconstruct a timeline later.
    """
    frame_index: int      # which frame this happened in
    timestamp_sec: float  # time in the video (frame / fps)
    fighter_id: int       # 0 or 1 (maps to Fighter 1 / Fighter 2)
    strike_type: str      # e.g. "jab", "cross", "kick"
    confidence: float     # classifier confidence (0-1)


class StatsTracker:
    """
    Tracks all strike events and computes summary statistics.

    Usage:
        tracker = StatsTracker(fps=12)
        tracker.log_strike(frame_idx=42, fighter_id=0, strike_type="jab", confidence=0.82)
        summary = tracker.get_summary()
    """

    def __init__(self, fps: float = 12.0, round_duration_sec: int = 300):
        """
        Args:
            fps:               Frames per second of processed video (used to compute timestamps)
            round_duration_sec: UFC rounds are 5 minutes = 300 seconds.
                               Used to group strikes into rounds.
        """
        self.fps = fps
        self.round_duration_sec = round_duration_sec
        self.events: list[StrikeEvent] = []

    def log_strike(
        self,
        frame_index: int,
        fighter_id: int,
        strike_type: str,
        confidence: float,
    ) -> None:
        """
        Record a detected strike.

        Args:
            frame_index:  The frame number where this strike was detected.
            fighter_id:   0 = Fighter 1, 1 = Fighter 2.
            strike_type:  One of STRIKE_TYPES.
            confidence:   Model confidence score.
        """
        if strike_type == "none":
            return  # don't log non-strike frames

        timestamp = frame_index / self.fps

        self.events.append(StrikeEvent(
            frame_index=frame_index,
            timestamp_sec=round(timestamp, 2),
            fighter_id=fighter_id,
            strike_type=strike_type,
            confidence=round(confidence, 3),
        ))

    def get_round(self, timestamp_sec: float) -> int:
        """
        Convert a timestamp into a round number (1-indexed).
        e.g. timestamp=400sec → round 2 (if rounds are 300sec each)
        """
        return int(timestamp_sec / self.round_duration_sec) + 1

    def get_summary(self) -> dict:
        """
        Compute full statistics summary from all logged events.

        Returns a nested dict you can display in the UI or export as JSON:
        {
          "total_strikes": 87,
          "fighters": {
            0: {
              "name": "Fighter 1",
              "total_strikes": 45,
              "by_type": {"jab": 20, "cross": 15, "kick": 10},
              "by_round": {1: 18, 2: 27},
              "strike_rate_per_min": 9.0
            },
            1: { ... }
          },
          "timeline": [
            {"frame": 42, "time": 3.5, "fighter": 0, "type": "jab", "confidence": 0.82},
            ...
          ]
        }
        """
        if not self.events:
            return {"total_strikes": 0, "fighters": {}, "timeline": []}

        # Compute total duration from last event
        total_duration_sec = (self.events[-1].timestamp_sec if self.events else 0) + 1

        fighters = {}
        for fighter_id in [0, 1]:
            fighter_events = [e for e in self.events if e.fighter_id == fighter_id]

            # Count strikes by type
            by_type = defaultdict(int)
            for e in fighter_events:
                by_type[e.strike_type] += 1

            # Count strikes by round
            by_round = defaultdict(int)
            for e in fighter_events:
                round_num = self.get_round(e.timestamp_sec)
                by_round[round_num] += 1

            # Strikes per minute
            total = len(fighter_events)
            rate = (total / total_duration_sec * 60) if total_duration_sec > 0 else 0

            fighters[fighter_id] = {
                "name": f"Fighter {fighter_id + 1}",
                "total_strikes": total,
                "by_type": dict(by_type),
                "by_round": dict(by_round),
                "strike_rate_per_min": round(rate, 1),
            }

        # Build flat timeline for replay/export
        timeline = [
            {
                "frame": e.frame_index,
                "time_sec": e.timestamp_sec,
                "fighter": e.fighter_id + 1,
                "type": e.strike_type,
                "confidence": e.confidence,
            }
            for e in self.events
        ]

        return {
            "total_strikes": len(self.events),
            "duration_sec": round(total_duration_sec, 1),
            "fighters": fighters,
            "timeline": timeline,
        }

    def export_json(self, path: str) -> None:
        """Save summary to a JSON file."""
        summary = self.get_summary()
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Stats exported to: {path}")

    def print_summary(self) -> None:
        """Print a readable summary to the console."""
        s = self.get_summary()
        print(f"\n{'='*40}")
        print(f"STRIKE SUMMARY  ({s['duration_sec']}s of footage)")
        print(f"{'='*40}")
        print(f"Total strikes detected: {s['total_strikes']}\n")

        for fid, fdata in s["fighters"].items():
            print(f"{fdata['name']}: {fdata['total_strikes']} strikes ({fdata['strike_rate_per_min']}/min)")
            for stype, count in fdata["by_type"].items():
                print(f"  {stype:<10} {count}")
            print()


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Simulate some strike events and check the output
    tracker = StatsTracker(fps=12.0)

    # Fake some events
    fake_strikes = [
        (10,  0, "jab",   0.91),
        (22,  1, "cross", 0.85),
        (35,  0, "kick",  0.77),
        (40,  0, "jab",   0.88),
        (55,  1, "jab",   0.72),
        (70,  0, "cross", 0.95),
        (90,  1, "kick",  0.80),
        (110, 0, "hook",  0.68),
    ]

    for frame, fighter, stype, conf in fake_strikes:
        tracker.log_strike(frame, fighter, stype, conf)

    tracker.print_summary()
