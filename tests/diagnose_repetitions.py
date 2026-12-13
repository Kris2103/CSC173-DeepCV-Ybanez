
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pose_detector import PoseDetector
from src.posture_analyzer import PostureAnalyzer
from src.repetition_counter import RepetitionCounter


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--exercise",
        choices=["squat", "shoulder"],
        required=True
    )

    parser.add_argument("--video", required=True)

    args = parser.parse_args()

    cap = cv2.VideoCapture(str(ROOT / args.video))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to open video.")

    analyzer = PostureAnalyzer()
    counter = RepetitionCounter(args.exercise)

    detector = None

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    records = []
    stages = Counter()
    primary_angles = []
    secondary_angles = []

    frame_count = 0
    last_timestamp = -1

    try:

        detector = PoseDetector()

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp = max(
                int(frame_count / fps * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp

            frame_count += 1

            # Use the same resolution as video testing
            height, width = frame.shape[:2]

            scale = min(
                640 / max(width, height), 1.0
            )

            if scale < 1.0:

                frame = cv2.resize(
                    frame,
                    (
                        max(1, int(width * scale)),
                        max(1, int(height * scale))
                    ),
                    interpolation=cv2.INTER_AREA
                )

            result = detector.detect(frame, timestamp)

            landmarks = (
                result.pose_world_landmarks[0]
                if result.pose_world_landmarks
                else None
            )

            analysis = analyzer.analyze(
                args.exercise, landmarks
            )

            rep_result = counter.update(analysis)

            primary = analysis["primary_angle"]
            secondary = analysis.get("secondary_angle")

            stages[analysis["stage"]] += 1

            if primary is not None:
                primary_angles.append(primary)

            if secondary is not None:
                secondary_angles.append(secondary)

            records.append({
                "frame": frame_count,
                "time_seconds": timestamp / 1000,
                "stage": analysis["stage"],
                "primary_angle": primary,
                "secondary_angle": secondary,
                "tracking_valid": analysis["tracking_valid"],
                "counter_state": rep_result["state"],
                "repetitions": rep_result["reps"],
                **analysis["angles"]
            })

    finally:

        cap.release()

        if detector is not None:
            detector.close()

    print("\nREPETITION DIAGNOSTIC SUMMARY")
    print("-" * 45)

    print("Exercise:", args.exercise)
    print("Video FPS:", fps)
    print("Processed frames:", frame_count)
    print("Counted repetitions:", counter.reps)

    print("\nMovement stage distribution:")

    for stage, count in stages.items():
        print(f"{stage}: {count} frames")

    print("\nPrimary angle statistics:")

    if primary_angles:

        for percentile in [0, 5, 25, 50, 75, 95, 100]:

            value = np.percentile(
                primary_angles, percentile
            )

            print(f"P{percentile}: {value:.2f}")

    if secondary_angles:

        print("\nSecondary angle statistics:")

        for percentile in [0, 5, 25, 50, 75, 95, 100]:

            value = np.percentile(
                secondary_angles, percentile
            )

            print(f"P{percentile}: {value:.2f}")

    # Save frame-level measurements
    output = (
        ROOT / "results" /
        f"{args.exercise}_repetition_diagnostic.csv"
    )

    output.parent.mkdir(
        parents=True, exist_ok=True
    )

    if records:

        with open(
            output, "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(records[0].keys())
            )

            writer.writeheader()
            writer.writerows(records)

        print("\nDiagnostic saved to:", output)


if __name__ == "__main__":
    main()