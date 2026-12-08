
import sys
import unittest

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.angle_calculator import calculate_angle


class TestAngles(unittest.TestCase):

    def test_right_angle(self):
        angle = calculate_angle(
            (0, 1), (0, 0), (1, 0)
        )
        self.assertAlmostEqual(angle, 90)

    def test_straight_angle(self):
        angle = calculate_angle(
            (-1, 0), (0, 0), (1, 0)
        )
        self.assertAlmostEqual(angle, 180)

    def test_acute_angle(self):
        angle = calculate_angle(
            (1, 1), (0, 0), (1, 0)
        )
        self.assertAlmostEqual(angle, 45)

    def test_invalid_points(self):
        angle = calculate_angle(
            (0, 0), (0, 0), (1, 0)
        )
        self.assertIsNone(angle)


if __name__ == "__main__":
    unittest.main(verbosity=2)