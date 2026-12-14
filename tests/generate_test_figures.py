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


METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]

METRIC_LABELS = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score"
]


# Read CSV results
def load_records(filename):

    path = RESULTS / filename

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:

        return list(csv.DictReader(file))


# Save a figure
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


# Add percentage labels above bars
def add_labels(ax, bars):

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=3,
        fontsize=9
    )


# Configure chart appearance
def configure_chart(ax):

    ax.set_ylim(0, 115)

    ax.set_yticks(
        np.arange(0, 101, 20)
    )

    ax.set_ylabel("Performance (%)")

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)


# Figure 1: Overall testing metrics
def plot_test_metrics(test):

    values = [
        float(test[metric]) * 100
        for metric in METRICS
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    bars = ax.bar(
        METRIC_LABELS,
        values,
        color=PRIMARY_COLOR,
        width=0.55
    )

    add_labels(ax, bars)

    configure_chart(ax)

    ax.set_title(
        "Independent Testing Performance\n"
        "Cleaned 3D MLP (81 Videos)",
        fontweight="bold"
    )

    save_figure(
        fig,
        "test_classification_metrics.png"
    )


# Figure 2: Validation and testing comparison
def plot_validation_comparison(test):

    validation = [62.50] * 4

    testing = [
        float(test[metric]) * 100
        for metric in METRICS
    ]

    x = np.arange(len(METRICS))

    width = 0.35

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    validation_bars = ax.bar(
        x - width / 2,
        validation,
        width,
        label="Validation (48 videos)",
        color=SECONDARY_COLOR
    )

    testing_bars = ax.bar(
        x + width / 2,
        testing,
        width,
        label="Testing (81 videos)",
        color=PRIMARY_COLOR
    )

    add_labels(ax, validation_bars)

    add_labels(ax, testing_bars)

    configure_chart(ax)

    ax.set_xticks(x)

    ax.set_xticklabels(METRIC_LABELS)

    ax.set_title(
        "Validation and Independent Testing Comparison",
        fontweight="bold"
    )

    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=False
    )

    save_figure(
        fig,
        "validation_test_comparison.png"
    )


# Figure 3: Testing confusion matrix
def plot_confusion_matrix(test):

    matrix = np.array([
        [
            int(test["tn"]),
            int(test["fp"])
        ],
        [
            int(test["fn"]),
            int(test["tp"])
        ]
    ])

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        matrix,
        cmap="Purples",
        vmin=0,
        vmax=matrix.max()
    )

    labels = ["Good Form", "Bad Form"]

    ax.set_xticks([0, 1])

    ax.set_yticks([0, 1])

    ax.set_xticklabels(labels)

    ax.set_yticklabels(labels)

    ax.set_xlabel("Predicted Label")

    ax.set_ylabel("Actual Label")

    ax.set_title(
        "Independent Testing Confusion Matrix\n"
        "81 Videos",
        fontweight="bold"
    )

    for row in range(2):

        for column in range(2):

            value = matrix[row, column]

            color = (
                "white"
                if value > matrix.max() / 2
                else "black"
            )

            ax.text(
                column,
                row,
                str(value),
                ha="center",
                va="center",
                fontsize=20,
                fontweight="bold",
                color=color
            )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04
    )

    save_figure(
        fig,
        "test_confusion_matrix.png"
    )


# Generate grouped performance charts
def plot_group_performance(
    records,
    column,
    names,
    colors,
    title,
    filename
):

    x = np.arange(len(METRICS))

    width = 0.75 / len(records)

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    for index, record in enumerate(records):

        values = [
            float(record[metric]) * 100
            for metric in METRICS
        ]

        offset = (
            index - (len(records) - 1) / 2
        ) * width

        group = record[column]

        samples = record["samples"]

        bars = ax.bar(
            x + offset,
            values,
            width,
            color=colors[index],
            label=f"{names[group]} (n={samples})"
        )

        add_labels(ax, bars)

    configure_chart(ax)

    ax.set_xticks(x)

    ax.set_xticklabels(METRIC_LABELS)

    ax.set_title(
        title,
        fontweight="bold"
    )

    ax.legend(
        loc="upper center",
        ncol=len(records),
        frameon=False
    )

    save_figure(
        fig,
        filename
    )


def main():

    print("\nFORMLY TESTING VISUALIZATIONS")
    print("-" * 50)

    test = load_records(
        "test_metrics.csv"
    )[0]

    exercises = load_records(
        "test_performance_by_exercise.csv"
    )

    views = load_records(
        "test_performance_by_camera_view.csv"
    )

    assert int(test["samples"]) == 81

    assert int(test["correct"]) == 47

    assert sum(
        int(row["samples"])
        for row in exercises
    ) == 81

    assert sum(
        int(row["samples"])
        for row in views
    ) == 81

    # Overall testing performance
    plot_test_metrics(test)

    # Validation versus testing
    plot_validation_comparison(test)

    # Testing confusion matrix
    plot_confusion_matrix(test)

    # Performance by exercise
    plot_group_performance(
        exercises,
        "exercise",
        {
            "shoulder": "Shoulder Press",
            "squat": "Bodyweight Squat"
        },
        [
            SECONDARY_COLOR,
            PRIMARY_COLOR
        ],
        "Independent Testing Performance by Exercise",
        "test_performance_by_exercise.png"
    )

    # Performance by camera view
    plot_group_performance(
        views,
        "view",
        {
            "diagonal": "Diagonal",
            "front": "Front",
            "side": "Side"
        },
        [
            PRIMARY_COLOR,
            DARK_COLOR,
            SECONDARY_COLOR
        ],
        "Independent Testing Performance by Camera View",
        "test_performance_by_camera_view.png"
    )

    print("\nAll five testing figures generated.")
    print("Output directory:", FIGURES)


if __name__ == "__main__":
    main()