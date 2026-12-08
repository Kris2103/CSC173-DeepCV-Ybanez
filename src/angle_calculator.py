
import numpy as np


def calculate_angle(a, b, c):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    magnitude = np.linalg.norm(ba) * np.linalg.norm(bc)

    if magnitude == 0:
        return None

    cosine = np.dot(ba, bc) / magnitude
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return float(angle)


def get_joint_angle(landmarks, a, b, c, width, height):
    points = [landmarks[a], landmarks[b], landmarks[c]]

    if any(point.visibility < 0.5 for point in points):
        return None

    coordinates = [
        (point.x * width, point.y * height)
        for point in points
    ]

    return calculate_angle(*coordinates)