# Formly - Final Model Export

## Selected Model

Cleaned 3D Multilayer Perceptron (MLP)

## Architecture

- Input features: 40
- Hidden layers: 64 and 32 neurons
- Output layer: 1 neuron
- Hidden activation: ReLU
- Output activation: Sigmoid
- Trainable parameters: 4,737

## Dataset

- Original videos: 300
- Training videos: 158
- Validation videos: 48
- Testing videos: 84
- Excluded training videos: 10

The excluded recordings were exact duplicates with
conflicting classification labels.

## Validation Results

- Accuracy: 62.50%
- Precision: 62.50%
- Recall: 62.50%
- F1-score: 62.50%
- Validation loss: 0.6711

## Exported Models

- formly_mlp_final.keras: Original trained Keras model
- formly_mlp_final.npz: NumPy inference parameters
- model_metadata.json: Model configuration and metadata

## NumPy Inference Verification

The NumPy implementation produced the same classification
decisions as the original Keras model on all 48 validation
videos.

Prediction agreement: 100%

TensorFlow is not required for local NumPy inference.

## Dataset Attribution

A Multi-View Raw Video Dataset of Seven Fitness
Exercises with Good/Bad Form Labels.

Contributors: Duddela Sai Prashanth, Priya Kamath,
Rakshith Bhandary, S Ashlesh Pai, Pratham PN,
Advith P, and Abhishek Mashetty.

Source:
https://data.mendeley.com/datasets/kgbb3yn47p/3

DOI: 10.17632/kgbb3yn47p.3

License: Creative Commons Attribution 4.0 International
https://creativecommons.org/licenses/by/4.0/

Dataset modifications include exercise selection,
subject-based splitting, duplicate removal from the
training set, and joint angle feature extraction.

## Limitations

The model has moderate classification performance and
was trained using whole-video statistical features.

Applying the model to short live movement windows
requires separate evaluation.

The model is intended to supplement rule-based
posture analysis and is not a standalone exercise
safety assessment.

The held-out testing dataset has not yet been evaluated.
