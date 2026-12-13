import numpy as np

# Support both package imports and direct script execution
if __package__:
    from .angle_calculator import calculate_angle
else:
    from angle_calculator import calculate_angle


# Calculate a joint angle using 3D world landmarks
def get_joint_angle_3d(landmarks, a, b, c):

    points = [
        landmarks[a],
        landmarks[b],
        landmarks[c]
    ]

    # Skip joints that are not clearly visible
    if any(
        point.visibility is None or
        point.visibility < 0.5
        for point in points
    ):
        return None

    # Get the x, y, and z coordinates
    coordinates = np.array([
        (point.x, point.y, point.z)
        for point in points
    ], dtype=float)

    # Check for invalid coordinates
    if not np.isfinite(coordinates).all():
        return None

    # Calculate the angle using the existing function
    return calculate_angle(*coordinates)