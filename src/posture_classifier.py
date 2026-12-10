from pathlib import Path

import numpy as np


# Default model location
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT_DIR / "models" / "formly_mlp_final.npz"


class PostureClassifier:

    def __init__(self, model_path=MODEL_PATH):

        self.model_path = Path(model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {self.model_path}"
            )

        # Load the trained model parameters
        with np.load(
            self.model_path,
            allow_pickle=False
        ) as model:

            self.W1 = model["W1"].copy()
            self.b1 = model["b1"].copy()

            self.W2 = model["W2"].copy()
            self.b2 = model["b2"].copy()

            self.W3 = model["W3"].copy()
            self.b3 = model["b3"].copy()

            self.feature_columns = (
                model["feature_columns"].tolist()
            )

            self.imputer_medians = (
                model["imputer_medians"].copy()
            )

            self.scaler_mean = (
                model["scaler_mean"].copy()
            )

            self.scaler_scale = (
                model["scaler_scale"].copy()
            )

            self.threshold = float(
                model["threshold"]
            )

            self.class_labels = (
                model["class_labels"].tolist()
            )

        self.input_size = len(self.feature_columns)

        self.validate_model()

    def validate_model(self):

        # Verify the expected model architecture
        expected_shapes = [
            (self.W1, (40, 64)),
            (self.b1, (64,)),
            (self.W2, (64, 32)),
            (self.b2, (32,)),
            (self.W3, (32, 1)),
            (self.b3, (1,)),
            (self.imputer_medians, (40,)),
            (self.scaler_mean, (40,)),
            (self.scaler_scale, (40,))
        ]

        for parameter, expected_shape in expected_shapes:

            if parameter.shape != expected_shape:
                raise ValueError(
                    "Invalid model parameter shape."
                )

            if not np.isfinite(parameter).all():
                raise ValueError(
                    "Invalid model parameter values."
                )

        if self.input_size != 40:
            raise ValueError("Expected 40 input features.")

        if len(set(self.feature_columns)) != 40:
            raise ValueError("Duplicate feature names.")

        if np.any(self.scaler_scale <= 0):
            raise ValueError("Invalid scaling parameters.")

        if not 0 < self.threshold < 1:
            raise ValueError("Invalid classification threshold.")

        if self.class_labels != ["Good Form", "Bad Form"]:
            raise ValueError("Invalid class labels.")

    @staticmethod
    def relu(x):

        return np.maximum(0, x)

    @staticmethod
    def sigmoid(x):

        # Prevent numerical overflow
        x = np.clip(x, -80, 80)

        return 1 / (1 + np.exp(-x))

    def preprocess(self, features):

        # Convert features into a NumPy array
        features = np.asarray(
            features,
            dtype=np.float64
        )

        if features.ndim == 1:
            features = features.reshape(1, -1)

        if (
            features.ndim != 2
            or features.shape[1] != self.input_size
            or features.shape[0] == 0
        ):
            raise ValueError(
                f"Expected {self.input_size} input features."
            )

        if np.isinf(features).any():
            raise ValueError(
                "Infinite feature values detected."
            )

        if np.isnan(features).all(axis=1).any():
            raise ValueError(
                "No valid features available."
            )

        # Replace missing values with training medians
        imputed = np.where(
            np.isnan(features),
            self.imputer_medians,
            features
        )

        # Standardize the features
        scaled = (
            imputed - self.scaler_mean
        ) / self.scaler_scale

        return scaled.astype(np.float32)

    def predict_proba(self, features):

        # Prepare the input features
        X = self.preprocess(features)

        # First hidden layer
        Z1 = X @ self.W1 + self.b1
        A1 = self.relu(Z1)

        # Second hidden layer
        Z2 = A1 @ self.W2 + self.b2
        A2 = self.relu(Z2)

        # Output layer
        Z3 = A2 @ self.W3 + self.b3

        probabilities = self.sigmoid(Z3).flatten()

        return probabilities

    def predict(self, features):

        probabilities = self.predict_proba(features)

        return (
            probabilities >= self.threshold
        ).astype(int)

    def classify(self, feature_dict):

        # Arrange features in the trained feature order
        missing_columns = [
            name for name in self.feature_columns
            if name not in feature_dict
        ]

        if missing_columns:
            raise ValueError(
                f"Missing feature columns: {missing_columns}"
            )

        features = [
            feature_dict[name]
            for name in self.feature_columns
        ]

        probability = float(
            self.predict_proba(features)[0]
        )

        prediction = int(
            probability >= self.threshold
        )

        return {
            "prediction": prediction,
            "label": self.class_labels[prediction],
            "bad_form_probability": probability,
            "good_form_probability": 1 - probability
        }