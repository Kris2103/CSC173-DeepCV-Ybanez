
import csv
import random
import re
from pathlib import Path
from collections import Counter

import cv2
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"

RESULTS.mkdir(exist_ok=True)
IMAGES.mkdir(exist_ok=True)

PATTERN = re.compile(
    r"subject_(\d+)_(shoulder|squat)_(good|bad)_(front|side|diagonal)\.mp4"
)


def scan_dataset():
    records = []

    for video in sorted(DATASET.rglob("*.mp4")):
        match = PATTERN.fullmatch(video.name)

        if not match:
            print(f"Skipped: {video.name}")
            continue

        subject, exercise, quality, view = match.groups()

        records.append({
            "subject": subject,
            "exercise": exercise,
            "quality": quality,
            "view": view,
            "path": video.relative_to(ROOT).as_posix()
        })

    return records


def split_dataset(records):
    participants = sorted({
        record["subject"] for record in records
    })

    random.Random(42).shuffle(participants)

    split_index = round(len(participants) * 0.70)

    development = set(participants[:split_index])
    testing = set(participants[split_index:])

    assert development.isdisjoint(testing)

    for record in records:
        record["split"] = (
            "development"
            if record["subject"] in development
            else "testing"
        )

    print("\nPARTICIPANT SPLIT")
    print("Development:", sorted(development))
    print("Testing:", sorted(testing))
    print("Development participants:", len(development))
    print("Testing participants:", len(testing))

    return records


def save_metadata(records):
    output = RESULTS / "dataset_metadata.csv"

    fields = [
        "subject",
        "exercise",
        "quality",
        "view",
        "path",
        "split"
    ]

    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nMetadata saved: {output.name}")


def print_statistics(records):
    print("\nDATASET STATISTICS")
    print("-" * 40)

    print("Total videos:", len(records))
    print("Participants:", len({
        r["subject"] for r in records
    }))

    print("\nExercises:")
    print(dict(Counter(r["exercise"] for r in records)))

    print("\nForm labels:")
    print(dict(Counter(r["quality"] for r in records)))

    print("\nCamera views:")
    print(dict(Counter(r["view"] for r in records)))

    print("\nDataset split:")
    print(dict(Counter(r["split"] for r in records)))

    print("\nVideos per participant:")
    print(dict(sorted(Counter(
        r["subject"] for r in records
    ).items())))


def create_sample_preview(records):
    categories = [
        ("squat", "good", "side"),
        ("squat", "bad", "side"),
        ("shoulder", "good", "front"),
        ("shoulder", "bad", "front")
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    for ax, category in zip(axes.flat, categories):
        exercise, quality, view = category

        sample = next(
            (
                r for r in records
                if r["exercise"] == exercise
                and r["quality"] == quality
                and r["view"] == view
                and r["split"] == "development"
            ),
            None
        )

        ax.axis("off")

        if sample is None:
            ax.set_title("Sample unavailable")
            continue

        cap = cv2.VideoCapture(str(ROOT / sample["path"]))

        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_count // 2
        )

        success, frame = cap.read()
        cap.release()

        if success:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ax.imshow(frame)
        else:
            ax.text(0.5, 0.5, "Frame unavailable",
                    ha="center", va="center")

        ax.set_title(
            f"{exercise.title()} - {quality.title()}\n"
            f"{view.title()} View"
        )

    fig.suptitle("Formly - Dataset Sample Preview")
    plt.tight_layout()

    output = IMAGES / "dataset_sample.png"
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nDataset preview saved: {output.name}")


def main():
    records = scan_dataset()

    if not records:
        print("Error: No valid dataset videos found.")
        return

    records = split_dataset(records)

    print_statistics(records)
    save_metadata(records)
    create_sample_preview(records)

    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()
