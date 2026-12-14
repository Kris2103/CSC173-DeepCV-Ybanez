import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from pose_detector import PoseDetector
from angle_calculator_3d import get_joint_angle_3d


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DATASET_SPLIT = RESULTS / "dataset_split.csv"

# Number of frames to process per second
SAMPLE_FPS = 10

# Joint landmark indices
JOINTS = {
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_shoulder": (23, 11, 13),
    "right_shoulder": (24, 12, 14)
}


STATISTICS = ["min", "max", "mean", "std", "range"]

FEATURE_COLUMNS = [
    f"{joint}_{stat}"
    for joint in JOINTS
    for stat in STATISTICS
]


VISIBILITY_COLUMNS = [
    f"{joint}_coverage"
    for joint in JOINTS
]


# Read the dataset split
def load_dataset():
    with DATASET_SPLIT.open(
        "r", encoding="utf-8"
    ) as file:
        return list(csv.DictReader(file))


# Calculate statistical features from joint angles
def summarize_angles(values):
    values = np.array(values, dtype=float)

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "range": None
        }

    minimum = float(np.min(values))
    maximum = float(np.max(values))

    return {
        "min": minimum,
        "max": maximum,
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "range": maximum - minimum
    }


# Extract 3D joint angles from one video
def extract_video_features(record):
    video_path = ROOT / record["path"]

    if not video_path.exists():
        raise FileNotFoundError(video_path)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to open video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    frame_number = 0
    sampled_frames = 0
    detected_frames = 0
    last_timestamp = -1
    next_sample_time = 0.0

    angle_values = {
        joint: [] for joint in JOINTS
    }

    detector = None

    try:
        # Create a new detector for each video
        detector = PoseDetector()

        while True:
            success, frame = cap.read()

            if not success:
                break

            frame_time = frame_number / fps
            frame_number += 1

            # Sample frames to reduce processing time
            if frame_time + 1e-9 < next_sample_time:
                continue

            next_sample_time += 1.0 / SAMPLE_FPS

            sampled_frames += 1

            timestamp_ms = max(
                int(frame_time * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            # Resize large frames while keeping aspect ratio
            height, width = frame.shape[:2]

            scale = min(
                640 / max(width, height),
                1.0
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

            # Detect body landmarks
            result = detector.detect(
                frame, timestamp_ms
            )

            # Skip frames without world landmarks
            if not result.pose_world_landmarks:
                continue

            detected_frames += 1

            # Use 3D world landmarks instead of image landmarks
            landmarks = result.pose_world_landmarks[0]

            # Calculate the eight 3D joint angles
            for joint, indices in JOINTS.items():
                a, b, c = indices

                angle = get_joint_angle_3d(
                    landmarks,
                    a, b, c
                )

                if angle is not None and np.isfinite(angle):
                    angle_values[joint].append(angle)

    finally:
        cap.release()

        if detector is not None:
            detector.close()

    if sampled_frames == 0:
        raise RuntimeError("No frames were processed")

    if detected_frames == 0:
        raise RuntimeError("No pose detected in video")

    if not any(angle_values.values()):
        raise RuntimeError("No valid joint angles extracted")

    # Store video information and original label
    features = {
        "subject": record["subject"],
        "exercise": record["exercise"],
        "quality": record["quality"],
        "view": record["view"],
        "split": record["split"],
        "path": record["path"],
        "label": 1 if record["quality"] == "bad" else 0,
        "total_frames": frame_number,
        "sampled_frames": sampled_frames,
        "detected_frames": detected_frames,
        "pose_detection_rate": round(
            detected_frames / sampled_frames * 100,
            2
        )
    }

    # Summarize the angles across the video
    for joint, values in angle_values.items():
        statistics = summarize_angles(values)

        for name, value in statistics.items():
            features[f"{joint}_{name}"] = (
                round(value, 4)
                if value is not None
                else None
            )

        # Record how often each angle was available
        features[f"{joint}_coverage"] = round(
            len(values) / sampled_frames,
            4
        )

    return features


# Save the extracted features into a CSV file
def save_features(records, output):
    fields = [
        "subject",
        "exercise",
        "quality",
        "view",
        "split",
        "path",
        "label",
        "total_frames",
        "sampled_frames",
        "detected_frames",
        "pose_detection_rate"
    ]

    fields += FEATURE_COLUMNS
    fields += VISIBILITY_COLUMNS

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)


# Save videos that could not be processed
def save_failures(failures, output):
    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=["path", "error"]
        )

        writer.writeheader()
        writer.writerows(failures)


# Select sample videos for initial testing
def select_samples(records):
    samples = []

    for exercise in ["squat", "shoulder"]:
        for quality in ["good", "bad"]:
            for view in ["front", "side", "diagonal"]:

                sample = next(
                    (
                        record for record in records
                        if record["split"] == "training"
                        and record["exercise"] == exercise
                        and record["quality"] == quality
                        and record["view"] == view
                    ),
                    None
                )

                if sample is not None:
                    samples.append(sample)

    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Formly 3D feature extraction"
    )

    parser.add_argument(
        "--sample",
        action="store_true",
        help="Process sample training videos only"
    )

    parser.add_argument(
        "--split",
        choices=["training", "validation", "testing", "development"],
        default="development"
    )

    args = parser.parse_args()

    records = load_dataset()

    # Select videos based on the requested dataset split
    if args.sample:
        records = select_samples(records)
        output_name = "sample_3d_features"

    elif args.split == "development":
        records = [
            record for record in records
            if record["split"] in [
                "training", "validation"
            ]
        ]

        output_name = "development_3d_features"

    else:
        records = [
            record for record in records
            if record["split"] == args.split
        ]

        output_name = f"{args.split}_3d_features"

    if not records:
        print("Error: No matching videos found.")
        return

    # Use separate filenames to preserve the 2D features
    output = RESULTS / f"{output_name}.csv"

    failure_output = RESULTS / (
        f"{output_name}_failures.csv"
    )

    extracted = []
    failures = []

    start_time = time.perf_counter()

    print("\nFORMLY 3D FEATURE EXTRACTION")
    print("-" * 50)
    print("Videos to process:", len(records))
    print("Target sampling FPS:", SAMPLE_FPS)
    print("Angle features:", len(FEATURE_COLUMNS))
    print("Coverage features:", len(VISIBILITY_COLUMNS))

    try:
        for index, record in enumerate(records, start=1):

            print(
                f"\n[{index}/{len(records)}] "
                f"{Path(record['path']).name}",
                flush=True
            )

            video_start = time.perf_counter()

            try:
                features = extract_video_features(record)
                extracted.append(features)

                elapsed = time.perf_counter() - video_start

                missing = sum(
                    features[column] is None
                    for column in FEATURE_COLUMNS
                )

                print(
                    "Sampled frames:",
                    features["sampled_frames"]
                )

                print(
                    "Pose detection rate:",
                    f"{features['pose_detection_rate']}%"
                )

                print("Missing angle features:", missing)
                print(f"Processing time: {elapsed:.2f}s")

            except Exception as error:
                failures.append({
                    "path": record["path"],
                    "error": str(error)
                })

                print(f"Failed: {error}")

            # Save progress after each video
            save_features(extracted, output)
            save_failures(failures, failure_output)

    except KeyboardInterrupt:
        print("\nFeature extraction interrupted.")

    finally:
        save_features(extracted, output)
        save_failures(failures, failure_output)

    total_time = time.perf_counter() - start_time

    print("\nEXTRACTION SUMMARY")
    print("-" * 50)
    print("Requested videos:", len(records))
    print("Successful videos:", len(extracted))
    print("Failed videos:", len(failures))
    print(
        "Unprocessed videos:",
        len(records) - len(extracted) - len(failures)
    )
    print(f"Total time: {total_time / 60:.2f} minutes")
    print("Features saved:", output.name)
    print("Failure log:", failure_output.name)


if __name__ == "__main__":
    main()