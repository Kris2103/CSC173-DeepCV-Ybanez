import unittest

from src.movement_analyzer import MovementAnalyzer


class TestMovementAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = MovementAnalyzer()

    # Create sample posture measurements
    def analyze(self, exercise, primary,
                secondary=None, valid=True):

        return self.analyzer.analyze({
            "exercise": exercise,
            "primary_angle": primary,
            "secondary_angle": secondary,
            "tracking_valid": valid
        })

    def test_squat_standing(self):

        result = self.analyze("squat", 145)

        self.assertEqual(result["stage"], "standing")

    def test_squat_bottom(self):

        result = self.analyze("squat", 115)

        self.assertEqual(result["stage"], "bottom")

    def test_squat_middle(self):

        result = self.analyze("squat", 130)

        self.assertEqual(result["stage"], "middle")

    def test_press_starting(self):

        result = self.analyze("shoulder", 105, 90)

        self.assertEqual(result["stage"], "starting")

    def test_press_overhead(self):

        result = self.analyze("shoulder", 155, 145)

        self.assertEqual(result["stage"], "overhead")

    def test_press_middle(self):

        result = self.analyze("shoulder", 130, 120)

        self.assertEqual(result["stage"], "middle")

    def test_press_not_overhead(self):

        result = self.analyze("shoulder", 155, 100)

        self.assertEqual(result["stage"], "middle")

    def test_tracking_loss(self):

        result = self.analyze(
            "squat", None, valid=False
        )

        self.assertFalse(result["tracking_valid"])
        self.assertEqual(result["stage"], "unknown")

    def test_missing_shoulder_angle(self):

        result = self.analyze("shoulder", 155)

        self.assertFalse(result["tracking_valid"])
        self.assertEqual(result["stage"], "unknown")

    def test_unsupported_exercise(self):

        with self.assertRaises(ValueError):

            self.analyze("running", 150)


if __name__ == "__main__":
    unittest.main()