import csv

import numpy as np

from evaluate_classifier import (
    RESULTS,
    TEST_FEATURES,
    PostureClassifier,
    load_records,
    verify_dataset,
    calculate_metrics
)


# Evaluate performance for each group
def evaluate_groups(records, actual, predicted, column):
    groups = sorted({
        row[column] for row in records
    })

    results = []

    for group in groups:

        mask = np.array([
            row[column] == group
            for row in records
        ])

        metrics = calculate_metrics(
            actual[mask],
            predicted[mask]
        )

        results.append({
            column: group,
            **metrics
        })

    return results


# Display evaluation results
def print_results(results, column):

    print(f"\nPERFORMANCE BY {column.upper()}")
    print("-" * 75)

    print(
        f"{column.title():<12}"
        f"{'Samples':>8}"
        f"{'Correct':>9}"
        f"{'Accuracy':>11}"
        f"{'Precision':>11}"
        f"{'Recall':>10}"
        f"{'F1-score':>10}"
    )

    for row in results:

        print(
            f"{row[column]:<12}"
            f"{row['samples']:>8}"
            f"{row['correct']:>9}"
            f"{row['accuracy']:>11.2%}"
            f"{row['precision']:>11.2%}"
            f"{row['recall']:>10.2%}"
            f"{row['f1_score']:>10.2%}"
        )


# Save aggregate results
def save_results(results, filename):

    output = RESULTS / filename

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    print("Results saved:", output.name)


def main():

    print("\nFORMLY TESTING GROUP EVALUATION")
    print("-" * 50)

    records = load_records(TEST_FEATURES)

    verify_dataset(records)

    classifier = PostureClassifier()

    features = np.array([
        [
            float(row[column])
            if row[column].strip()
            else np.nan
            for column in classifier.feature_columns
        ]
        for row in records
    ], dtype=np.float64)

    actual = np.array([
        int(row["label"])
        for row in records
    ], dtype=int)

    probabilities = classifier.predict_proba(features)

    predicted = (
        probabilities >= classifier.threshold
    ).astype(int)

    # Verify consistency with the previous evaluation
    overall = calculate_metrics(actual, predicted)

    saved = load_records(
        RESULTS / "test_metrics.csv"
    )[0]

    for metric, value in overall.items():
        assert np.isclose(
            value, float(saved[metric])
        )

    print("Overall testing results verified.")

    # Evaluate each exercise
    exercise_results = evaluate_groups(
        records,
        actual,
        predicted,
        "exercise"
    )

    print_results(
        exercise_results,
        "exercise"
    )

    save_results(
        exercise_results,
        "test_performance_by_exercise.csv"
    )

    # Evaluate each camera view
    view_results = evaluate_groups(
        records,
        actual,
        predicted,
        "view"
    )

    print_results(
        view_results,
        "view"
    )

    save_results(
        view_results,
        "test_performance_by_camera_view.csv"
    )

    # Verify sample and prediction counts
    for results in [
        exercise_results,
        view_results
    ]:

        assert sum(
            row["samples"] for row in results
        ) == overall["samples"]

        assert sum(
            row["correct"] for row in results
        ) == overall["correct"]

    print("\nAll group evaluation checks passed.")
    print("Model weights unchanged.")


if __name__ == "__main__":
    main()