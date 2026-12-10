import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

# Add the source folder to the Python path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from angle_calculator_3d import get_joint_angle_3d


# Create sample landmarks for testing
def landmark(x, y, z, visibility=1.0):

    return SimpleNamespace(
        x=x,
        y=y,
        z=z,
        visibility=visibility
    )


class TestAngles3D(unittest.TestCase):

    # Test a 90-degree angle
    def test_right_angle(self):

        points = [
            landmark(1, 0, 0),
            landmark(0, 0, 0),
            landmark(0, 0, 1)
        ]

        angle = get_joint_angle_3d(points, 0, 1, 2)

        self.assertAlmostEqual(angle, 90.0)


    # Test a straight angle
    def test_straight_angle(self):

        points = [
            landmark(1, 1, 1),
            landmark(0, 0, 0),
            landmark(-1, -1, -1)
        ]

        angle = get_joint_angle_3d(points, 0, 1, 2)

        self.assertAlmostEqual(angle, 180.0)


    # Test a 45-degree angle
    def test_acute_angle(self):

        points = [
            landmark(1, 0, 0),
            landmark(0, 0, 0),
            landmark(1, 0, 1)
        ]

        angle = get_joint_angle_3d(points, 0, 1, 2)

        self.assertAlmostEqual(angle, 45.0)


    # Test overlapping points
    def test_invalid_angle(self):

        points = [
            landmark(0, 0, 0),
            landmark(0, 0, 0),
            landmark(1, 1, 1)
        ]

        self.assertIsNone(
            get_joint_angle_3d(points, 0, 1, 2)
        )


    # Test landmarks with low visibility
    def test_low_visibility(self):

        points = [
            landmark(1, 0, 0, visibility=0.2),
            landmark(0, 0, 0),
            landmark(0, 0, 1)
        ]

        self.assertIsNone(
            get_joint_angle_3d(points, 0, 1, 2)
        )


    # Test invalid coordinates
    def test_invalid_coordinates(self):

        points = [
            landmark(float("nan"), 0, 0),
            landmark(0, 0, 0),
            landmark(0, 0, 1)
        ]

        self.assertIsNone(
            get_joint_angle_3d(points, 0, 1, 2)
        )


if __name__ == "__main__":
    unittest.main()