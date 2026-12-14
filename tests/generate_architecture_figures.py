
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Diagram colors
PRIMARY = "#9678C5"
SECONDARY = "#C9B9E3"
LIGHT = "#F1EBF8"
DARK = "#49365F"
TEXT = "#30263D"
WHITE = "#FFFFFF"


def draw_box(ax, x, y, width, height, text,
             color=LIGHT, fontsize=11):

    box = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=color,
        edgecolor=PRIMARY,
        linewidth=1.5,
        zorder=3
    )

    ax.add_patch(box)

    ax.text(
        x, y, text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=TEXT,
        fontweight="medium",
        zorder=4
    )


def draw_arrow(ax, start, end):

    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=14,
        linewidth=1.5,
        color=PRIMARY,
        zorder=2
    )

    ax.add_patch(arrow)


def save_figure(fig, filename):

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor=WHITE,
        pad_inches=0.3
    )

    plt.close(fig)

    print(f"Saved: {path}")


def generate_system_architecture():

    fig, ax = plt.subplots(figsize=(13, 11))

    fig.patch.set_facecolor(WHITE)

    ax.set_xlim(0, 14)
    ax.set_ylim(0, 12)
    ax.axis("off")

    ax.text(
        7, 11.6,
        "Formly System Architecture",
        ha="center",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    ax.text(
        7, 11.15,
        "Real-Time Exercise Posture Detection",
        ha="center",
        fontsize=12,
        color=TEXT
    )

    # Input and pose estimation
    draw_box(ax, 7, 10.3, 4.8, 0.75,
             "Webcam / Recorded Video")

    draw_box(ax, 7, 9.2, 4.8, 0.75,
             "OpenCV Frame Processing")

    draw_box(ax, 7, 8.1, 4.8, 0.75,
             "MediaPipe Pose Landmarker\n(Pre-trained Lite Model)")

    draw_box(ax, 7, 7.0, 4.8, 0.75,
             "3D Joint Angle Calculation\n8 Joint Angles",
             SECONDARY)

    draw_arrow(ax, (7, 9.925), (7, 9.575))
    draw_arrow(ax, (7, 8.825), (7, 8.475))
    draw_arrow(ax, (7, 7.725), (7, 7.375))

    # Rule-based analysis branch
    draw_box(ax, 3.6, 5.8, 5.5, 0.8,
             "Rule-Based Posture Analysis",
             SECONDARY)

    draw_arrow(ax, (5.8, 6.625), (3.6, 6.2))

    draw_box(ax, 1.9, 4.3, 3.2, 0.9,
             "Posture Feedback")

    draw_box(ax, 5.3, 4.3, 3.2, 0.9,
             "Movement Stage\nAnalysis")

    draw_box(ax, 5.3, 2.9, 3.2, 0.9,
             "State-Based\nRepetition Counting")

    draw_arrow(ax, (2.7, 5.4), (1.9, 4.75))
    draw_arrow(ax, (4.5, 5.4), (5.3, 4.75))
    draw_arrow(ax, (5.3, 3.85), (5.3, 3.35))

    # Classification branch
    draw_box(ax, 10.4, 5.8, 5.5, 0.8,
             "Statistical Feature Extraction\n40 Features",
             SECONDARY)

    draw_arrow(ax, (8.2, 6.625), (10.4, 6.2))

    draw_box(ax, 10.4, 4.7, 4.5, 0.75,
             "Median Imputation")

    draw_box(ax, 10.4, 3.6, 4.5, 0.75,
             "Feature Standardization")

    draw_box(ax, 10.4, 2.5, 4.5, 0.75,
             "Trained MLP\n40 - 64 - 32 - 1")

    draw_box(ax, 10.4, 1.4, 4.5, 0.75,
             "Good Form / Bad Form",
             SECONDARY)

    draw_arrow(ax, (10.4, 5.4), (10.4, 5.075))
    draw_arrow(ax, (10.4, 4.325), (10.4, 3.975))
    draw_arrow(ax, (10.4, 3.225), (10.4, 2.875))
    draw_arrow(ax, (10.4, 2.125), (10.4, 1.775))

    # Application outputs
    draw_box(ax, 3.6, 1.4, 6.3, 0.9,
             "Application Interface\nFeedback and Repetition Count",
             SECONDARY)

    draw_arrow(ax, (1.9, 3.85), (1.9, 1.85))
    draw_arrow(ax, (5.3, 2.45), (5.3, 1.85))

    ax.text(
        10.4, 0.65,
        "Experimental live prediction or\nwhole-video terminal classification",
        ha="center",
        va="center",
        fontsize=10,
        color=DARK
    )

    ax.text(
        3.6, 0.65,
        "Independent of MLP classification",
        ha="center",
        va="center",
        fontsize=10,
        color=DARK
    )

    save_figure(fig, "system_architecture.png")


def generate_mlp_architecture():

    fig, ax = plt.subplots(figsize=(13, 7))

    fig.patch.set_facecolor(WHITE)

    ax.set_xlim(-0.8, 10.8)
    ax.set_ylim(-2.0, 7.6)
    ax.axis("off")

    ax.text(
        5, 7.1,
        "Formly Posture Classification Model",
        ha="center",
        fontsize=23,
        fontweight="bold",
        color=DARK
    )

    ax.text(
        5, 6.6,
        "Cleaned 3D Multilayer Perceptron",
        ha="center",
        fontsize=13,
        color=TEXT
    )

    # Representative neurons for each layer
    layers = [
        {
            "x": 0.5,
            "positions": [1, 2, 3, 4, 5],
            "title": "Input Layer",
            "description": "40 features",
            "activation": "Standardized input"
        },
        {
            "x": 3.5,
            "positions": [0.5, 1.5, 2.5, 3.5, 4.5, 5.5],
            "title": "Hidden Layer 1",
            "description": "64 neurons",
            "activation": "ReLU"
        },
        {
            "x": 6.5,
            "positions": [1, 2, 3, 4, 5],
            "title": "Hidden Layer 2",
            "description": "32 neurons",
            "activation": "ReLU"
        },
        {
            "x": 9.5,
            "positions": [3],
            "title": "Output Layer",
            "description": "1 neuron",
            "activation": "Sigmoid"
        }
    ]

    # Fully connected layers
    for left, right in zip(layers[:-1], layers[1:]):

        for y1 in left["positions"]:
            for y2 in right["positions"]:

                ax.plot(
                    [left["x"], right["x"]],
                    [y1, y2],
                    color=PRIMARY,
                    alpha=0.25,
                    linewidth=0.9,
                    zorder=1
                )

    # Draw neurons and layer labels
    for index, layer in enumerate(layers):

        color = LIGHT if index == 0 else SECONDARY

        if index == 3:
            color = PRIMARY

        ax.scatter(
            [layer["x"]] * len(layer["positions"]),
            layer["positions"],
            s=850,
            color=color,
            edgecolors=PRIMARY,
            linewidths=1.5,
            zorder=3
        )

        ax.text(
            layer["x"], -0.25,
            layer["title"],
            ha="center",
            fontsize=12,
            fontweight="bold",
            color=DARK
        )

        ax.text(
            layer["x"], -0.65,
            layer["description"],
            ha="center",
            fontsize=11,
            color=TEXT
        )

        ax.text(
            layer["x"], -1.0,
            layer["activation"],
            ha="center",
            fontsize=10,
            color=TEXT
        )

    ax.text(
        9.5, 4.1,
        "Bad Form Score",
        ha="center",
        fontsize=11,
        color=DARK
    )

    ax.text(
        9.5, 2.0,
        "Score < 0.5: Good Form\nScore >= 0.5: Bad Form",
        ha="center",
        fontsize=10,
        color=TEXT
    )

    ax.text(
        5, -1.55,
        "4,737 trainable parameters | Binary classification",
        ha="center",
        fontsize=12,
        fontweight="bold",
        color=DARK
    )

    ax.text(
        5, -1.9,
        "Representative neurons are shown for visualization.",
        ha="center",
        fontsize=9,
        color=TEXT
    )

    save_figure(fig, "mlp_architecture.png")


def main():

    print("Generating Formly architecture diagrams...\n")

    generate_system_architecture()
    generate_mlp_architecture()

    print("\nArchitecture diagrams generated successfully!")


if __name__ == "__main__":
    main()