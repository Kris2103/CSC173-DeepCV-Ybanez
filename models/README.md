# Formly — Final Model Export

## Selected Model

Cleaned 3D Multilayer Perceptron (MLP)

Model version: 1.0

The model was selected from eight evaluated configurations
based on the highest validation F1-score.

## Architecture

| Component | Configuration |
|---|---|
| Input features | 40 |
| Hidden layers | 64 and 32 neurons |
| Hidden activation | ReLU |
| Output neurons | 1 |
| Output activation | Sigmoid |
| Trainable parameters | 4,737 |
| Classification threshold | 0.5 |

Class labels:

- 0 — Good Form
- 1 — Bad Form

## Dataset

| Partition | Original | Excluded | Retained |
|---|---:|---:|---:|
| Training | 168 | 10 | 158 |
| Validation | 48 | 0 | 48 |
| Testing | 84 | 3 | 81 |
| Total | 300 | 13 | 287 |

Ten training recordings with conflicting duplicate labels
were excluded before training the cleaned models.

Three testing recordings that duplicated training recordings
were excluded before evaluating test predictions.

The model was not retrained after testing exclusions.

## Feature Extraction

The model uses 40 statistical features derived from eight
joint angles calculated using MediaPipe 3D world landmarks.

Each joint contributes five features:

- Minimum
- Maximum
- Mean
- Standard deviation
- Range

Features are aggregated over complete exercise recordings.

Median imputation and StandardScaler are fitted using the
cleaned training dataset only.

## Training Configuration

| Parameter | Value |
|---|---|
| Framework | TensorFlow/Keras |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | Binary Cross-Entropy |
| Batch size | 16 |
| Maximum epochs | 50 |
| Actual epochs | 27 |
| Best epoch | 17 |
| Early stopping patience | 10 |
| Random seed | 42 |
| Training time | 14.08 seconds |

## Classification Results

Bad Form is the positive class for precision, recall,
and F1-score.

| Metric | Validation | Held-out testing |
|---|---:|---:|
| Samples | 48 | 81 |
| Correct predictions | 30 | 47 |
| Incorrect predictions | 18 | 34 |
| Accuracy | 62.50% | 58.02% |
| Precision | 62.50% | 56.82% |
| Recall | 62.50% | 62.50% |
| F1-score | 62.50% | 59.52% |

Validation loss: 0.6711

### Testing Confusion Matrix

| Actual / Predicted | Good Form | Bad Form |
|---|---:|---:|
| Good Form | 22 | 19 |
| Bad Form | 15 | 25 |

### Testing Performance by Exercise

| Exercise | Samples | Accuracy | F1-score |
|---|---:|---:|---:|
| Squat | 39 | 66.67% | 68.29% |
| Shoulder press | 42 | 50.00% | 51.16% |

### Testing Performance by Camera View

| View | Samples | Accuracy | F1-score |
|---|---:|---:|---:|
| Front | 28 | 60.71% | 64.52% |
| Side | 25 | 52.00% | 53.85% |
| Diagonal | 28 | 60.71% | 59.26% |

## Exported Models

| File | Description |
|---|---|
| formly_mlp_final.keras | Original trained Keras model |
| formly_mlp_final.npz | NumPy model weights and preprocessing parameters |
| model_metadata.json | Model configuration and evaluation metadata |

## NumPy Inference Verification

The NumPy implementation reproduced the classification
decisions of the original Keras model on all 48 validation
samples.

| Verification metric | Result |
|---|---:|
| Matching predictions | 48/48 |
| Prediction agreement | 100% |
| Maximum preprocessing difference | 0 |
| Maximum probability difference | 1.1921 × 10⁻⁷ |

Prediction agreement represents implementation consistency,
not classification accuracy.

TensorFlow is not required for local NumPy inference.

## Application Integration

The trained MLP supplements rule-based posture analysis.

Recorded video mode uses whole-video statistical features
and performs classification after uninterrupted video
completion.

Webcam mode uses experimental rolling movement features.

| Live inference setting | Value |
|---|---|
| Target sampling rate | 10 FPS |
| Nominal window duration | 10 seconds |
| Maximum window samples | 100 |
| Minimum usable samples | 50 |
| Prediction update interval | 1 second |

The live classifier has not been independently evaluated.

The integrated application and offline extraction pipeline
use different pose estimation schedules. Exact feature
parity has not been established.

## Evaluation Artifacts

- [Classification metrics](../results/test_metrics.csv)
- [Performance by exercise](../results/test_performance_by_exercise.csv)
- [Performance by camera view](../results/test_performance_by_camera_view.csv)
- [Evaluation figures](../results/figures/)
- [Model metadata](model_metadata.json)
- [Training notebook](../notebooks/Formly_MLP_Training.ipynb)

## Dataset Attribution

A Multi-View Raw Video Dataset of Seven Fitness Exercises
with Good/Bad Form Labels, Version 3.

Contributors: Duddela Sai Prashanth, Priya Kamath,
Rakshith Bhandary, S Ashlesh Pai, Pratham PN,
Advith P, and Abhishek Mashetty.

Source:
https://data.mendeley.com/datasets/kgbb3yn47p/3

DOI: 10.17632/kgbb3yn47p.3

License: Creative Commons Attribution 4.0 International
https://creativecommons.org/licenses/by/4.0/

Dataset modifications include exercise selection,
participant-based splitting, duplicate removal from
training and testing partitions, joint angle feature
extraction, and statistical feature aggregation.

## Limitations

- Limited classification performance on held-out recordings.
- Limited number of dataset participant identifiers.
- Performance varies across exercises and camera views.
- Duplicate recordings and labeling inconsistencies may
  affect dataset reliability.
- Exact duplicate detection does not identify all possible
  near-duplicate recordings.
- Repeated validation-based model selection may introduce bias.
- Estimated 3D landmarks may contain measurement errors.
- The model was trained using whole-video statistical features.
- Live rolling-window classification requires separate
  evaluation.
- Exact offline and application feature parity has not
  been established.

The model is intended to supplement rule-based posture
analysis and is not a standalone exercise safety assessment.