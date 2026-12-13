
import numpy as np

from .angle_calculator_3d import get_joint_angle_3d


# Joint landmark indices
JOINTS = {
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
    "left_hip": (11, 23, 25),
    "right_hip": (12, 24, 26),
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_shoulder": (23, 11, 13),
    "right_shoulder": (24, 12, 14)
}


# Initial squat thresholds
SQUAT_STANDING_ANGLE = 160
SQUAT_BOTTOM_ANGLE = 100
KNEE_DIFFERENCE_LIMIT = 20

# Initial shoulder press thresholds
PRESS_START_ANGLE = 100
PRESS_EXTENDED_ANGLE = 160
PRESS_OVERHEAD_ANGLE = 150
PRESS_START_SHOULDER_MIN = 60
PRESS_START_SHOULDER_MAX = 120
ELBOW_DIFFERENCE_LIMIT = 20


class PostureAnalyzer:

    # Calculate all eight 3D joint angles
    def calculate_angles(self, landmarks):

        angles = {
            joint: None for joint in JOINTS
        }

        if landmarks is None or len(landmarks) < 33:
            return angles

        for joint, (a, b, c) in JOINTS.items():

            angle = get_joint_angle_3d(
                landmarks, a, b, c
            )

            if angle is not None and np.isfinite(angle):
                angles[joint] = float(angle)

        return angles

    # Check if an angle is valid
    @staticmethod
    def is_valid_angle(angle):

        return (
            angle is not None
            and np.isfinite(angle)
            and 0 <= angle <= 180
        )

    # Calculate the average of available angles
    def average_angle(self, *angles):

        valid_angles = [
            angle for angle in angles
            if self.is_valid_angle(angle)
        ]

        if not valid_angles:
            return None

        return float(np.mean(valid_angles))

    # Analyze the current squat position
    def analyze_squat(self, angles):

        left_knee = angles.get("left_knee")
        right_knee = angles.get("right_knee")

        knee_angle = self.average_angle(
            left_knee, right_knee
        )

        result = {
            "exercise": "squat",
            "stage": "unknown",
            "primary_angle": knee_angle,
            "feedback": [],
            "tracking_valid": False
        }

        # Check if at least one knee is visible
        if knee_angle is None:

            result["feedback"].append(
                "Make sure your legs are visible."
            )

            return result

        result["tracking_valid"] = True

        # Determine the current squat position
        if knee_angle >= SQUAT_STANDING_ANGLE:

            result["stage"] = "standing"

            result["feedback"].append(
                "Ready for the next squat."
            )

        elif knee_angle <= SQUAT_BOTTOM_ANGLE:

            result["stage"] = "bottom"

            result["feedback"].append(
                "Target depth reached."
            )

        else:

            result["stage"] = "middle"

            result["feedback"].append(
                "Keep the movement controlled."
            )

        # Check for uneven knee movement
        if (
            self.is_valid_angle(left_knee)
            and self.is_valid_angle(right_knee)
        ):

            difference = abs(
                left_knee - right_knee
            )

            if difference > KNEE_DIFFERENCE_LIMIT:

                result["feedback"].append(
                    "Try to keep both legs balanced."
                )

        return result
    
    # Analyze the current shoulder press position
    def analyze_shoulder_press(self, angles):

        left_elbow = angles.get("left_elbow")
        right_elbow = angles.get("right_elbow")

        left_shoulder = angles.get("left_shoulder")
        right_shoulder = angles.get("right_shoulder")

        # Use sides with valid elbow and shoulder angles
        valid_sides = []

        for elbow, shoulder in [
            (left_elbow, left_shoulder),
            (right_elbow, right_shoulder)
        ]:

            if (
                self.is_valid_angle(elbow)
                and self.is_valid_angle(shoulder)
            ):
                valid_sides.append((elbow, shoulder))

        result = {
            "exercise": "shoulder",
            "stage": "unknown",
            "primary_angle": None,
            "secondary_angle": None,
            "feedback": [],
            "tracking_valid": False
        }

        # Check if enough landmarks are visible
        if not valid_sides:

            result["feedback"].append(
                "Make sure your arms are visible."
            )

            return result

        # Calculate average elbow and shoulder angles
        elbow_angle = float(np.mean([
            side[0] for side in valid_sides
        ]))

        shoulder_angle = float(np.mean([
            side[1] for side in valid_sides
        ]))

        result["primary_angle"] = elbow_angle
        result["secondary_angle"] = shoulder_angle
        result["tracking_valid"] = True

        # Check the starting position
        if (
            elbow_angle <= PRESS_START_ANGLE
            and PRESS_START_SHOULDER_MIN
            <= shoulder_angle
            <= PRESS_START_SHOULDER_MAX
        ):

            result["stage"] = "starting"

            result["feedback"].append(
                "Ready for the next press."
            )

        # Check the overhead position
        elif (
            elbow_angle >= PRESS_EXTENDED_ANGLE
            and shoulder_angle >= PRESS_OVERHEAD_ANGLE
        ):

            result["stage"] = "overhead"

            result["feedback"].append(
                "Target extension reached."
            )

        else:

            result["stage"] = "middle"

            result["feedback"].append(
                "Keep the movement controlled."
            )

            # Check if the arms are extended overhead
            if (
                elbow_angle >= PRESS_EXTENDED_ANGLE
                and shoulder_angle < PRESS_OVERHEAD_ANGLE
            ):

                result["feedback"].append(
                    "Raise your arms overhead if comfortable."
                )

        # Check for uneven arm movement
        if (
            self.is_valid_angle(left_elbow)
            and self.is_valid_angle(right_elbow)
        ):

            difference = abs(
                left_elbow - right_elbow
            )

            if difference > ELBOW_DIFFERENCE_LIMIT:

                result["feedback"].append(
                    "Try to keep both arms balanced."
                )

        return result

        # Analyze the selected exercise
    def analyze(self, exercise, landmarks):

        angles = self.calculate_angles(landmarks)

        if exercise == "squat":
            result = self.analyze_squat(angles)

        elif exercise == "shoulder":
            result = self.analyze_shoulder_press(angles)

        else:
            raise ValueError("Unsupported exercise.")

        result["angles"] = angles

        return result

        # Determine the current feedback status
    def get_feedback_status(self, analysis):

        if not analysis["tracking_valid"]:
            return "Tracking unavailable"

        angles = analysis["angles"]

        if analysis["exercise"] == "squat":

            left = angles.get("left_knee")
            right = angles.get("right_knee")

            limit = KNEE_DIFFERENCE_LIMIT

        else:

            left = angles.get("left_elbow")
            right = angles.get("right_elbow")

            limit = ELBOW_DIFFERENCE_LIMIT

        # Check if both sides can be evaluated
        if not (
            self.is_valid_angle(left)
            and self.is_valid_angle(right)
        ):
            return "Limited visibility"

        # Check for uneven movement
        if abs(left - right) > limit:
            return "Adjustment suggested"

        # Check shoulder press extension
        if analysis["exercise"] == "shoulder":

            elbow = analysis.get("primary_angle")
            shoulder = analysis.get("secondary_angle")

            if (
                self.is_valid_angle(elbow)
                and self.is_valid_angle(shoulder)
                and elbow >= PRESS_EXTENDED_ANGLE
                and shoulder < PRESS_OVERHEAD_ANGLE
            ):
                return "Adjustment suggested"

        return "No checked issue detected"