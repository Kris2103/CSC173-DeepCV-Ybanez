
import csv
import random
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

INPUT_FILE = RESULTS / "dataset_metadata.csv"
OUTPUT_FILE = RESULTS / "dataset_split.csv"


# Read the existing dataset metadata
def load_metadata():
    with INPUT_FILE.open("r", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Divide the development participants into training and validation
def split_dataset(records):
    development = sorted({
        r["subject"] for r in records
        if r["split"] == "development"
    })

    testing = {
        r["subject"] for r in records
        if r["split"] == "testing"
    }

    # Check the original dataset split
    assert len(records) == 300
    assert len(development) == 18
    assert len(testing) == 7
    assert set(development).isdisjoint(testing)

    # Use a fixed seed to make the split reproducible
    random.Random(42).shuffle(development)

    training = set(development[:14])
    validation = set(development[14:])

    # Check that participants do not overlap
    assert training.isdisjoint(validation)
    assert training.isdisjoint(testing)
    assert validation.isdisjoint(testing)

    for record in records:
        subject = record["subject"]

        if subject in training:
            record["split"] = "training"

        elif subject in validation:
            record["split"] = "validation"

        elif subject in testing:
            record["split"] = "testing"

        else:
            raise ValueError(f"Unknown participant: {subject}")

    print("\nPARTICIPANT SPLIT")
    print("-" * 40)

    print("Training:", sorted(training))
    print("Validation:", sorted(validation))
    print("Testing:", sorted(testing))

    print("\nTraining participants:", len(training))
    print("Validation participants:", len(validation))
    print("Testing participants:", len(testing))

    return records


# Save the new split without changing the original metadata
def save_split(records):
    fields = [
        "subject",
        "exercise",
        "quality",
        "view",
        "path",
        "split"
    ]

    with OUTPUT_FILE.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"\nDataset split saved: {OUTPUT_FILE.name}")


# Display the number of videos in each set
def print_statistics(records):
    print("\nDATASET STATISTICS")
    print("-" * 40)

    total = len(records)

    for split in ["training", "validation", "testing"]:
        subset = [
            r for r in records
            if r["split"] == split
        ]

        participants = {
            r["subject"] for r in subset
        }

        print(f"\n{split.upper()}")
        print("Participants:", len(participants))
        print("Videos:", len(subset))
        print("Percentage:", f"{len(subset) / total * 100:.2f}%")

        print("Exercises:", dict(Counter(
            r["exercise"] for r in subset
        )))

        print("Form labels:", dict(Counter(
            r["quality"] for r in subset
        )))

        print("Camera views:", dict(Counter(
            r["view"] for r in subset
        )))


def main():
    if not INPUT_FILE.exists():
        print("Error: Dataset metadata file not found.")
        return

    records = load_metadata()

    # Keep a copy of the original testing video paths
    original_testing = {
        r["path"] for r in records
        if r["split"] == "testing"
    }

    records = split_dataset(records)

    counts = Counter(r["split"] for r in records)

    # Verify the expected number of videos
    assert counts["training"] == 168
    assert counts["validation"] == 48
    assert counts["testing"] == 84

    current_testing = {
        r["path"] for r in records
        if r["split"] == "testing"
    }

    # Make sure the original testing videos are unchanged
    assert original_testing == current_testing

    print_statistics(records)
    save_split(records)

    print("\nNo participant overlap detected.")
    print("Original testing set preserved.")
    print("Dataset splitting completed!")


if __name__ == "__main__":
    main()