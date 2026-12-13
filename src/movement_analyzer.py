
# Thresholds used for repetition counting
SQUAT_START = 140
SQUAT_TARGET = 120

PRESS_START = 110
PRESS_TARGET = 150
PRESS_OVERHEAD = 140

PRESS_SHOULDER_MIN = 60
PRESS_SHOULDER_MAX = 120

STABLE_FRAMES = {
    "squat": 2,
    "shoulder": 3
}


class MovementAnalyzer:

    # Determine movement stages for repetition counting
    def analyze(self, analysis):

        exercise = analysis["exercise"]

        if exercise not in STABLE_FRAMES:
            raise ValueError("Unsupported exercise.")

        primary = analysis.get("primary_angle")
        secondary = analysis.get("secondary_angle")

        result = {
            "exercise": exercise,
            "stage": "unknown",
            "tracking_valid": False
        }

        # Skip unavailable measurements
        if not analysis["tracking_valid"]:
            return result

        if primary is None:
            return result

        if exercise == "shoulder" and secondary is None:
            return result

        result["tracking_valid"] = True
        result["stage"] = "middle"

        # Detect squat movement stages
        if exercise == "squat":

            if primary >= SQUAT_START:
                result["stage"] = "standing"

            elif primary <= SQUAT_TARGET:
                result["stage"] = "bottom"

        # Detect shoulder press movement stages
        elif exercise == "shoulder":

            if (
                primary <= PRESS_START
                and PRESS_SHOULDER_MIN
                <= secondary
                <= PRESS_SHOULDER_MAX
            ):

                result["stage"] = "starting"

            elif (
                primary >= PRESS_TARGET
                and secondary >= PRESS_OVERHEAD
            ):

                result["stage"] = "overhead"

        return result