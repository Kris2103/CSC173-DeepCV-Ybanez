
import unittest

from src.posture_analyzer import PostureAnalyzer


class TestPostureAnalyzer(unittest.TestCase):

    def setUp(self):
        self.analyzer = PostureAnalyzer()

    # Test squat movement stages
    def test_squat_stages(self):

        cases = [
            (175, 172, "standing"),
            (130, 125, "middle"),
            (90, 95, "bottom"),
            (90, 120, "middle"),
            (170, None, "standing"),
            (None, None, "unknown")
        ]

        for left, right, expected in cases:

            with self.subTest(left=left, right=right):

                result = self.analyzer.analyze_squat({
                    "left_knee": left,
                    "right_knee": right
                })

                self.assertEqual(result["stage"], expected)

                self.assertEqual(
                    result["tracking_valid"],
                    expected != "unknown"
                )

    # Test shoulder press movement stages
    def test_shoulder_press_stages(self):

        cases = [
            (90, 95, 90, 95, "starting"),
            (130, 135, 125, 130, "middle"),
            (170, 175, 165, 170, "overhead"),
            (130, 165, 140, 165, "middle"),
            (170, 175, 90, 95, "middle"),
            (170, None, 165, None, "overhead"),
            (None, None, None, None, "unknown"),
            (170, None, None, 165, "unknown")
        ]

        for le, re, ls, rs, expected in cases:

            with self.subTest(
                le=le, re=re, ls=ls, rs=rs
            ):

                result = self.analyzer.analyze_shoulder_press({
                    "left_elbow": le,
                    "right_elbow": re,
                    "left_shoulder": ls,
                    "right_shoulder": rs
                })

                self.assertEqual(result["stage"], expected)

                self.assertEqual(
                    result["tracking_valid"],
                    expected != "unknown"
                )

    # Test squat feedback
    def test_squat_feedback(self):

        cases = [
            (90, 95, "No checked issue detected"),
            (90, 120, "Adjustment suggested"),
            (170, None, "Limited visibility"),
            (None, None, "Tracking unavailable")
        ]

        for left, right, expected in cases:

            with self.subTest(left=left, right=right):

                angles = {
                    "left_knee": left,
                    "right_knee": right
                }

                result = self.analyzer.analyze_squat(angles)
                result["angles"] = angles

                self.assertEqual(
                    self.analyzer.get_feedback_status(result),
                    expected
                )

    # Test shoulder press feedback
    def test_shoulder_press_feedback(self):

        cases = [
            (170, 175, 165, 170,
             "No checked issue detected"),

            (130, 165, 140, 165,
             "Adjustment suggested"),

            (170, 175, 90, 95,
             "Adjustment suggested")
        ]

        for le, re, ls, rs, expected in cases:

            with self.subTest(
                le=le, re=re, ls=ls, rs=rs
            ):

                angles = {
                    "left_elbow": le,
                    "right_elbow": re,
                    "left_shoulder": ls,
                    "right_shoulder": rs
                }

                result = self.analyzer.analyze_shoulder_press(
                    angles
                )

                result["angles"] = angles

                self.assertEqual(
                    self.analyzer.get_feedback_status(result),
                    expected
                )

    # Test analysis without detected landmarks
    def test_missing_landmarks(self):

        for exercise in ["squat", "shoulder"]:

            with self.subTest(exercise=exercise):

                result = self.analyzer.analyze(
                    exercise, None
                )

                self.assertFalse(result["tracking_valid"])
                self.assertEqual(result["stage"], "unknown")

    # Test unsupported exercise
    def test_unsupported_exercise(self):

        with self.assertRaises(ValueError):

            self.analyzer.analyze("running", None)

    # Test invalid angle values
    def test_invalid_angles(self):

        for angle in [
            None, float("nan"), float("inf"), -10, 190
        ]:

            with self.subTest(angle=angle):

                self.assertFalse(
                    self.analyzer.is_valid_angle(angle)
                )


if __name__ == "__main__":
    unittest.main()