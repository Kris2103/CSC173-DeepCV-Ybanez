import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pose_detector import PoseDetector
from src.posture_analyzer import PostureAnalyzer
from src.movement_analyzer import (
    MovementAnalyzer,
    STABLE_FRAMES
)
from src.repetition_counter import RepetitionCounter


RESULTS = ROOT / "results"

REFERENCE_FILE = (
    RESULTS / "repetition_test_reference.csv"
)


# Load manual reference counts
def load_references():

    with REFERENCE_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        return list(csv.DictReader(file))


# Resize frames for pose detection
def resize_frame(frame):

    height, width = frame.shape[:2]

    if max(height, width) <= 640:
        return frame

    scale = 640 / max(height, width)

    return cv2.resize(
        frame,
        (
            int(width * scale),
            int(height * scale)
        ),
        interpolation=cv2.INTER_AREA
    )


# Evaluate one exercise video
def evaluate_video(record):

    exercise = record["exercise"]

    video_path = ROOT / record["path"]

    manual_reps = int(record["manual_reps"])

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Cannot open video: {video_path}"
        )

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0

    detector = PoseDetector()

    posture_analyzer = PostureAnalyzer()

    movement_analyzer = MovementAnalyzer()

    counter = RepetitionCounter(
        exercise=exercise,
        stable_frames=STABLE_FRAMES[exercise]
    )

    total_frames = 0
    detected_frames = 0
    valid_frames = 0

    last_timestamp = -1

    predicted_reps = 0

    start_time = time.perf_counter()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            timestamp_ms = max(
                int(total_frames / source_fps * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            total_frames += 1

            frame = resize_frame(frame)

            result = detector.detect(
                frame,
                timestamp_ms
            )

            landmarks = None

            if result.pose_world_landmarks:

                landmarks = (
                    result.pose_world_landmarks[0]
                )

                detected_frames += 1

            if landmarks is not None:

                analysis = posture_analyzer.analyze(
                    exercise,
                    landmarks
                )

                movement = movement_analyzer.analyze(
                    analysis
                )

            else:

                movement = {
                    "exercise": exercise,
                    "stage": "unknown",
                    "tracking_valid": False
                }

            if movement["tracking_valid"]:
                valid_frames += 1

            count_result = counter.update(movement)

            predicted_reps = count_result["reps"]

    finally:

        cap.release()

        detector.close()

    elapsed = time.perf_counter() - start_time

    if total_frames == 0:
        raise RuntimeError("No frames processed.")

    absolute_error = abs(
        manual_reps - predicted_reps
    )

    count_agreement = max(
        0.0,
        1 - absolute_error / manual_reps
    ) if manual_reps > 0 else float(
        predicted_reps == 0
    )

    return {
        **record,
        "manual_reps": manual_reps,
        "predicted_reps": predicted_reps,
        "absolute_error": absolute_error,
        "count_agreement": count_agreement,
        "exact_match": int(
            manual_reps == predicted_reps
        ),
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "valid_frames": valid_frames,
        "pose_detection_rate": (
            detected_frames / total_frames
        ),
        "valid_tracking_rate": (
            valid_frames / total_frames
        ),
        "processing_seconds": elapsed,
        "processing_fps": (
            total_frames / elapsed
        )
    }


# Calculate aggregate counting metrics
def calculate_summary(records):

    manual_total = sum(
        row["manual_reps"]
        for row in records
    )

    predicted_total = sum(
        row["predicted_reps"]
        for row in records
    )

    total_error = sum(
        row["absolute_error"]
        for row in records
    )

    exact_matches = sum(
        row["exact_match"]
        for row in records
    )

    total_frames = sum(
        row["total_frames"]
        for row in records
    )

    detected_frames = sum(
        row["detected_frames"]
        for row in records
    )

    valid_frames = sum(
        row["valid_frames"]
        for row in records
    )

    total_time = sum(
        row["processing_seconds"]
        for row in records
    )

    return {
        "videos": len(records),
        "manual_reps": manual_total,
        "predicted_reps": predicted_total,
        "total_absolute_error": total_error,
        "mean_absolute_error": (
            total_error / len(records)
        ),
        "count_agreement": max(
            0.0,
            1 - total_error / manual_total
        ),
        "exact_matches": exact_matches,
        "exact_match_rate": (
            exact_matches / len(records)
        ),
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "valid_frames": valid_frames,
        "pose_detection_rate": (
            detected_frames / total_frames
        ),
        "valid_tracking_rate": (
            valid_frames / total_frames
        ),
        "processing_seconds": total_time,
        "processing_fps": (
            total_frames / total_time
        )
    }


# Save evaluation results
def save_results(records, filename):

    output = RESULTS / filename

    with output.open(
        "w", encoding="utf-8", newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )

        writer.writeheader()
        writer.writerows(records)

    print("Results saved:", output.name)


# Display aggregate results
def print_summary(name, summary):

    print(f"\n{name}")
    print("-" * 50)

    print("Videos:", summary["videos"])

    print("Manual reps:", summary["manual_reps"])

    print(
        "Predicted reps:",
        summary["predicted_reps"]
    )

    print(
        "Total absolute error:",
        summary["total_absolute_error"]
    )

    print(
        f"Mean absolute error: "
        f"{summary['mean_absolute_error']:.2f}"
    )

    print(
        f"Count agreement: "
        f"{summary['count_agreement']:.2%}"
    )

    print(
        f"Exact count matches: "
        f"{summary['exact_matches']}"
        f"/{summary['videos']}"
    )

    print(
        f"Exact match rate: "
        f"{summary['exact_match_rate']:.2%}"
    )

    print(
        f"Pose detection rate: "
        f"{summary['pose_detection_rate']:.2%}"
    )

    print(
        f"Valid tracking rate: "
        f"{summary['valid_tracking_rate']:.2%}"
    )

    print(
        f"Processing FPS: "
        f"{summary['processing_fps']:.2f}"
    )


def main():

    print("\nFORMLY REPETITION COUNTING EVALUATION")
    print("-" * 50)

    references = load_references()

    assert len(references) == 12

    assert sum(
        int(row["manual_reps"])
        for row in references
    ) == 159

    assert len({
        row["path"] for row in references
    }) == 12

    assert all(
        int(row["manual_reps"]) > 0
        for row in references
    )

    print("Manual reference verification passed.")

    print("Testing videos:", len(references))

    print("Manual repetitions: 159")

    results = []

    for index, record in enumerate(
        references, start=1
    ):

        print(
            f"\n[{index}/{len(references)}] "
            f"{record['exercise']} | "
            f"{record['quality']} | "
            f"{record['view']}"
        )

        result = evaluate_video(record)

        results.append(result)

        print(
            "Manual repetitions:",
            result["manual_reps"]
        )

        print(
            "Predicted repetitions:",
            result["predicted_reps"]
        )

        print(
            "Absolute error:",
            result["absolute_error"]
        )

        print(
            f"Processing FPS: "
            f"{result['processing_fps']:.2f}"
        )

    overall = calculate_summary(results)

    print_summary(
        "OVERALL REPETITION COUNTING RESULTS",
        overall
    )

    save_results(
        results,
        "repetition_test_details.csv"
    )

    save_results(
        [overall],
        "repetition_test_metrics.csv"
    )

    # Evaluate each exercise separately
    exercise_results = []

    for exercise in ["shoulder", "squat"]:

        group = [
            row for row in results
            if row["exercise"] == exercise
        ]

        summary = calculate_summary(group)

        exercise_results.append({
            "exercise": exercise,
            **summary
        })

        print_summary(
            exercise.upper(),
            summary
        )

    save_results(
        exercise_results,
        "repetition_test_by_exercise.csv"
    )

    print("\nRepetition evaluation completed.")
    print("Existing movement thresholds unchanged.")


if __name__ == "__main__":
    main()