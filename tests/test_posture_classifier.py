import unittest

import numpy as np

from src.posture_classifier import PostureClassifier


class TestPostureClassifier(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.classifier = PostureClassifier()

    def test_model_loading(self):

        self.assertEqual(
            self.classifier.input_size,
            40
        )

        self.assertEqual(
            self.classifier.threshold,
            0.5
        )

        self.assertEqual(
            self.classifier.class_labels,
            ["Good Form", "Bad Form"]
        )

    def test_preprocessing(self):

        features = self.classifier.scaler_mean.copy()

        scaled = self.classifier.preprocess(features)

        self.assertEqual(scaled.shape, (1, 40))

        np.testing.assert_allclose(
            scaled,
            np.zeros((1, 40)),
            atol=1e-6
        )

    def test_missing_value_imputation(self):

        features = (
            self.classifier.imputer_medians.copy()
        )

        features[0] = np.nan

        scaled = self.classifier.preprocess(features)

        self.assertTrue(
            np.isfinite(scaled).all()
        )

    def test_probability_range(self):

        features = (
            self.classifier.imputer_medians.copy()
        )

        probability = (
            self.classifier.predict_proba(features)[0]
        )

        self.assertGreaterEqual(probability, 0)
        self.assertLessEqual(probability, 1)

    def test_prediction_label(self):

        features = (
            self.classifier.imputer_medians.copy()
        )

        prediction = (
            self.classifier.predict(features)[0]
        )

        self.assertIn(prediction, [0, 1])

    def test_batch_prediction(self):

        features = np.tile(
            self.classifier.imputer_medians,
            (5, 1)
        )

        predictions = self.classifier.predict(features)

        self.assertEqual(
            predictions.shape,
            (5,)
        )

    def test_invalid_feature_count(self):

        with self.assertRaises(ValueError):

            self.classifier.predict(
                np.zeros(39)
            )

    def test_infinite_features(self):

        features = np.zeros(40)
        features[0] = np.inf

        with self.assertRaises(ValueError):

            self.classifier.predict(features)

    def test_all_missing_features(self):

        features = np.full(40, np.nan)

        with self.assertRaises(ValueError):

            self.classifier.predict(features)

    def test_dictionary_classification(self):

        features = dict(zip(
            self.classifier.feature_columns,
            self.classifier.imputer_medians
        ))

        result = self.classifier.classify(features)

        self.assertIn(
            result["label"],
            ["Good Form", "Bad Form"]
        )

        self.assertAlmostEqual(
            result["good_form_probability"]
            + result["bad_form_probability"],
            1.0
        )

    def test_missing_dictionary_features(self):

        with self.assertRaises(ValueError):

            self.classifier.classify({})


if __name__ == "__main__":
    unittest.main()