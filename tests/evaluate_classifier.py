import csv
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.posture_classifier import PostureClassifier


RESULTS = ROOT / "results"

TEST_FEATURES = RESULTS / "testing_3d_clean_features.csv"

ORIGINAL_FEATURES = RESULTS / "testing_3d_features.csv"

DUPLICATE_REPORT = RESULTS / "full_duplicate_video_report.csv"


# Read records from a CSV file
def load_records(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


# Calculate binary classification metrics
def calculate_metrics(actual, predicted):
    tn = int(np.sum((actual == 0) & (predicted == 0)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tp = int(np.sum((actual == 1) & (predicted == 1)))

    total = len(actual)

    accuracy = (tp + tn) / total if total else 0

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0 else 0
    )

    return {
        "samples": total,
        "correct": tp + tn,
        "incorrect": fp + fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }


# Verify the testing dataset before inference
def verify_dataset(records):
    original = load_records(ORIGINAL_FEATURES)
    duplicates = load_records(DUPLICATE_REPORT)

    excluded_paths = {
        row["Path"]
        for row in duplicates
        if row["Split"] == "testing"
    }

    original_paths = {
        row["path"] for row in original
    }

    retained_paths = {
        row["path"] for row in records
    }

    assert len(original) == 84
    assert len(original_paths) == 84
    assert len(records) == 81
    assert len(retained_paths) == 81
    assert len(excluded_paths) == 3

    assert retained_paths == (
        original_paths - excluded_paths
    )

    assert all(
        row["split"] == "testing"
        for row in records
    )

    assert len({
        row["subject"] for row in records
    }) == 7

    assert sum(
        row["label"] == "0"
        for row in records
    ) == 41

    assert sum(
        row["label"] == "1"
        for row in records
    ) == 40

    assert all(
        row["label"] == (
            "1" if row["quality"] == "bad" else "0"
        )
        for row in records
    )

    print("Testing dataset verification passed.")


# Save aggregate evaluation results
def save_metrics(metrics):
    output = RESULTS / "test_metrics.csv"

    with output.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(metrics.keys())
        )

        writer.writeheader()
        writer.writerow(metrics)

    return output


def main():
    print("\nFORMLY INDEPENDENT MODEL EVALUATION")
    print("-" * 50)

    records = load_records(TEST_FEATURES)

    verify_dataset(records)

    # Load the existing trained model
    classifier = PostureClassifier()

    feature_columns = classifier.feature_columns

    assert len(feature_columns) == 40
    assert classifier.threshold == 0.5

    # Use the same feature order as training
    features = np.array([
        [
            float(row[column])
            if row[column].strip()
            else np.nan
            for column in feature_columns
        ]
        for row in records
    ], dtype=np.float64)

    actual = np.array([
        int(row["label"])
        for row in records
    ], dtype=int)

    assert features.shape == (81, 40)

    assert not np.isinf(features).any()

    assert not np.isnan(features).all(axis=1).any()

    missing = int(np.isnan(features).sum())

    missing_rate = missing / features.size * 100

    print("\nDATASET INFORMATION")
    print("-" * 50)

    print("Testing videos:", len(records))
    print("Input features:", len(feature_columns))
    print("Feature matrix:", features.shape)
    print("Missing features:", missing)
    print(f"Missing feature rate: {missing_rate:.2f}%")
    print("Good form videos:", np.sum(actual == 0))
    print("Bad form videos:", np.sum(actual == 1))
    print("Classification threshold:", classifier.threshold)

    # Predict using the saved training preprocessing
    probabilities = classifier.predict_proba(features)

    predicted = (
        probabilities >= classifier.threshold
    ).astype(int)

    assert probabilities.shape == (81,)
    assert np.isfinite(probabilities).all()

    metrics = calculate_metrics(actual, predicted)

    print("\nINDEPENDENT TESTING RESULTS")
    print("-" * 50)

    print("Total videos:", metrics["samples"])
    print("Correct predictions:", metrics["correct"])
    print("Incorrect predictions:", metrics["incorrect"])

    print(f"Accuracy:  {metrics['accuracy']:.2%}")
    print(f"Precision: {metrics['precision']:.2%}")
    print(f"Recall:    {metrics['recall']:.2%}")
    print(f"F1-score:  {metrics['f1_score']:.2%}")

    print("\nCONFUSION MATRIX")
    print("-" * 50)

    print("                 Predicted Good  Predicted Bad")

    print(
        f"Actual Good      "
        f"{metrics['tn']:14d}"
        f"{metrics['fp']:15d}"
    )

    print(
        f"Actual Bad       "
        f"{metrics['fn']:14d}"
        f"{metrics['tp']:15d}"
    )

    print("\nCLASSIFICATION DETAILS")
    print("-" * 50)

    print("True negatives:", metrics["tn"])
    print("False positives:", metrics["fp"])
    print("False negatives:", metrics["fn"])
    print("True positives:", metrics["tp"])

    output = save_metrics(metrics)

    print("\nResults saved:", output.name)
    print("Model weights unchanged.")
    print("Training preprocessing unchanged.")
    print("Independent evaluation completed.")


if __name__ == "__main__":
    main()