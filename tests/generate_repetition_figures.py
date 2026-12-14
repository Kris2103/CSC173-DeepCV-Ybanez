import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

RESULTS = ROOT / "results"

FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)


# Formly color palette
PRIMARY_COLOR = "#9678C5"
SECONDARY_COLOR = "#C9B9E3"
DARK_COLOR = "#70539D"
LIGHT_COLOR = "#E5DCF3"


# Load evaluation results
def load_records(filename):

    with (RESULTS / filename).open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        return list(csv.DictReader(file))


# Configure chart appearance
def configure_chart(ax):

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)


# Save the generated figure
def save_figure(fig, filename):

    output = FIGURES / filename

    fig.tight_layout()

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("Saved:", output.name)


# Figure 1: Manual versus predicted counts
def plot_repetition_comparison(exercises, overall):

    records = exercises + [overall]

    labels = [
        "Shoulder Press",
        "Bodyweight Squat",
        "Overall"
    ]

    manual = [
        int(row["manual_reps"])
        for row in records
    ]

    predicted = [
        int(row["predicted_reps"])
        for row in records
    ]

    x = np.arange(len(labels))

    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    manual_bars = ax.bar(
        x - width / 2,
        manual,
        width,
        label="Manual Reference",
        color=SECONDARY_COLOR
    )

    predicted_bars = ax.bar(
        x + width / 2,
        predicted,
        width,
        label="Formly Prediction",
        color=PRIMARY_COLOR
    )

    ax.bar_label(manual_bars, padding=3)

    ax.bar_label(predicted_bars, padding=3)

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylabel("Repetitions")

    ax.set_ylim(0, max(manual) * 1.25)

    ax.set_title(
        "Manual and Predicted Repetition Counts",
        fontweight="bold"
    )

    ax.legend(frameon=False)

    configure_chart(ax)

    save_figure(
        fig,
        "repetition_count_comparison.png"
    )


# Figure 2: Count agreement
def plot_count_agreement(exercises, overall):

    records = exercises + [overall]

    labels = [
        "Shoulder Press",
        "Bodyweight Squat",
        "Overall"
    ]

    values = [
        float(row["count_agreement"]) * 100
        for row in records
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        labels,
        values,
        color=[
            SECONDARY_COLOR,
            PRIMARY_COLOR,
            DARK_COLOR
        ],
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_ylim(0, 110)

    ax.set_yticks(np.arange(0, 101, 20))

    ax.set_ylabel("Count Agreement (%)")

    ax.set_title(
        "Independent Repetition Count Agreement\n"
        "12 Testing Videos",
        fontweight="bold"
    )

    configure_chart(ax)

    save_figure(
        fig,
        "repetition_count_agreement.png"
    )


# Figure 3: Development versus testing
def plot_development_comparison(exercises, overall):

    labels = [
        "Shoulder Press",
        "Bodyweight Squat",
        "Overall"
    ]

    development = [
        11 / 12 * 100,
        14 / 14 * 100,
        25 / 26 * 100
    ]

    testing = [
        float(row["count_agreement"]) * 100
        for row in exercises + [overall]
    ]

    x = np.arange(len(labels))

    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    development_bars = ax.bar(
        x - width / 2,
        development,
        width,
        label="Development (2 videos)",
        color=SECONDARY_COLOR
    )

    testing_bars = ax.bar(
        x + width / 2,
        testing,
        width,
        label="Independent Testing (12 videos)",
        color=PRIMARY_COLOR
    )

    ax.bar_label(
        development_bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.bar_label(
        testing_bars,
        fmt="%.2f%%",
        padding=3
    )

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.set_ylim(0, 125)

    ax.set_yticks(np.arange(0, 101, 20))

    ax.set_ylabel("Count Agreement (%)")

    ax.set_title(
        "Development and Independent Counting Comparison",
        fontweight="bold"
    )

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False
    )

    configure_chart(ax)

    save_figure(
        fig,
        "repetition_development_test_comparison.png"
    )


# Figure 4: Processing speed
def plot_processing_speed(exercises, overall):

    labels = [
        "Shoulder Press",
        "Bodyweight Squat",
        "Overall"
    ]

    values = [
        float(row["processing_fps"])
        for row in exercises + [overall]
    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        labels,
        values,
        color=[
            SECONDARY_COLOR,
            PRIMARY_COLOR,
            DARK_COLOR
        ],
        width=0.55
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    ax.axhline(
        30,
        color="#777777",
        linestyle="--",
        label="30 FPS Reference"
    )

    ax.set_ylim(0, max(values) * 1.3)

    ax.set_ylabel("Frames per Second")

    ax.set_title(
        "Repetition Counting Processing Speed\n"
        "Without GUI Rendering or MLP Inference",
        fontweight="bold"
    )

    ax.legend(frameon=False)

    configure_chart(ax)

    save_figure(
        fig,
        "repetition_processing_fps.png"
    )


def main():

    print("\nFORMLY REPETITION COUNTING FIGURES")
    print("-" * 50)

    overall = load_records(
        "repetition_test_metrics.csv"
    )[0]

    exercise_records = load_records(
        "repetition_test_by_exercise.csv"
    )

    exercises = [
        next(
            row for row in exercise_records
            if row["exercise"] == exercise
        )
        for exercise in ["shoulder", "squat"]
    ]

    # Verify the evaluation results
    assert int(overall["videos"]) == 12

    assert int(overall["manual_reps"]) == 159

    assert int(overall["predicted_reps"]) == 109

    assert int(overall["total_absolute_error"]) == 50

    assert sum(
        int(row["manual_reps"])
        for row in exercises
    ) == 159

    assert sum(
        int(row["predicted_reps"])
        for row in exercises
    ) == 109

    plot_repetition_comparison(
        exercises, overall
    )

    plot_count_agreement(
        exercises, overall
    )

    plot_development_comparison(
        exercises, overall
    )

    plot_processing_speed(
        exercises, overall
    )

    print("\nAll four repetition figures generated.")

    print("Output directory:", FIGURES)


if __name__ == "__main__":
    main()