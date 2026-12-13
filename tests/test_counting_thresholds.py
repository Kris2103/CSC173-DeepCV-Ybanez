
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.repetition_counter import RepetitionCounter


# Convert CSV values into angles
def read_angle(value):

    if value is None or value == "":
        return None

    return float(value)


# Evaluate repetition counting thresholds
def evaluate(exercise, start, target,
             stable_frames, overhead=140):

    path = (
        ROOT / "results" /
        f"{exercise}_repetition_diagnostic.csv"
    )

    counter = RepetitionCounter(
        exercise=exercise,
        stable_frames=stable_frames
    )

    with open(path, encoding="utf-8-sig") as file:

        records = csv.DictReader(file)

        for row in records:

            primary = read_angle(
                row["primary_angle"]
            )

            secondary = read_angle(
                row.get("secondary_angle")
            )

            valid = (
                row["tracking_valid"] == "True"
                and primary is not None
            )

            stage = "unknown"

            if valid:

                stage = "middle"

                if exercise == "squat":

                    if primary >= start:
                        stage = "standing"

                    elif primary <= target:
                        stage = "bottom"

                else:

                    if secondary is None:

                        valid = False
                        stage = "unknown"

                    elif (
                        primary <= start
                        and 60 <= secondary <= 120
                    ):

                        stage = "starting"

                    elif (
                        primary >= target
                        and secondary >= overhead
                    ):

                        stage = "overhead"

            counter.update({
                "exercise": exercise,
                "stage": stage,
                "tracking_valid": valid
            })

    return counter.reps


def main():

    print("FORMLY COUNTING THRESHOLD EXPERIMENT")
    print("-" * 55)

    # Compare squat configurations
    squat_cases = [
        (160, 100, 3),
        (160, 100, 2),
        (150, 110, 3),
        (150, 110, 2),
        (145, 115, 3),
        (145, 115, 2),
        (140, 120, 3),
        (140, 120, 2)
    ]

    print("\nSQUAT")
    print("Manual repetitions: 14")
    print("-" * 55)

    print(
        f"{'Standing':>10}"
        f"{'Bottom':>10}"
        f"{'Stable':>10}"
        f"{'Count':>10}"
        f"{'Error':>10}"
    )

    for start, target, stable in squat_cases:

        count = evaluate(
            "squat", start, target, stable
        )

        error = abs(14 - count)

        print(
            f"{start:>10}"
            f"{target:>10}"
            f"{stable:>10}"
            f"{count:>10}"
            f"{error:>10}"
        )

    # Compare shoulder press configurations
    shoulder_cases = [
        (100, 160, 150, 3),
        (100, 160, 150, 2),
        (105, 155, 145, 3),
        (105, 155, 145, 2),
        (110, 150, 140, 3),
        (110, 150, 140, 2),
        (115, 145, 135, 3),
        (115, 145, 135, 2)
    ]

    print("\nSHOULDER PRESS")
    print("Manual repetitions: 12")
    print("-" * 65)

    print(
        f"{'Starting':>10}"
        f"{'Extended':>10}"
        f"{'Overhead':>10}"
        f"{'Stable':>10}"
        f"{'Count':>10}"
        f"{'Error':>10}"
    )

    for start, target, overhead, stable in shoulder_cases:

        count = evaluate(
            "shoulder",
            start,
            target,
            stable,
            overhead
        )

        error = abs(12 - count)

        print(
            f"{start:>10}"
            f"{target:>10}"
            f"{overhead:>10}"
            f"{stable:>10}"
            f"{count:>10}"
            f"{error:>10}"
        )


if __name__ == "__main__":
    main()