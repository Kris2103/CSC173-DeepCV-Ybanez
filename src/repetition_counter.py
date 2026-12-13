
# Repetition counting settings
EXERCISE_STAGES = {
    "squat": ("standing", "bottom"),
    "shoulder": ("starting", "overhead")
}


class RepetitionCounter:

    def __init__(
        self,
        exercise="squat",
        stable_frames=3,
        max_missing_frames=10
    ):

        if stable_frames < 1 or max_missing_frames < 1:
            raise ValueError("Frame limits must be positive.")

        self.stable_frames = stable_frames
        self.max_missing_frames = max_missing_frames

        self.set_exercise(exercise)

    # Set the selected exercise
    def set_exercise(self, exercise):

        if exercise not in EXERCISE_STAGES:
            raise ValueError("Unsupported exercise.")

        self.exercise = exercise

        self.start_stage, self.target_stage = (
            EXERCISE_STAGES[exercise]
        )

        self.reset()

    # Reset the repetition counter
    def reset(self):

        self.reps = 0
        self.state = "waiting_for_start"

        self.candidate_stage = None
        self.candidate_frames = 0

        self.missing_frames = 0

    # Reset an incomplete movement without losing completed reps
    def reset_movement(self):

        self.state = "waiting_for_start"

        self.candidate_stage = None
        self.candidate_frames = 0

    # Update the counter using the posture analysis result
    def update(self, analysis):

        if analysis.get("exercise") != self.exercise:
            raise ValueError("Exercise does not match counter.")

        stage = analysis.get("stage", "unknown")
        tracking_valid = analysis.get("tracking_valid", False)

        rep_completed = False

        # Handle missing or invalid landmarks
        if not tracking_valid or stage == "unknown":

            self.missing_frames += 1

            self.candidate_stage = None
            self.candidate_frames = 0

            if self.missing_frames >= self.max_missing_frames:
                self.reset_movement()

            return self.get_result(rep_completed)

        self.missing_frames = 0

        # Ignore intermediate movement stages
        if stage not in (self.start_stage, self.target_stage):

            self.candidate_stage = None
            self.candidate_frames = 0

            return self.get_result(rep_completed)

        # Confirm a stage across consecutive frames
        if stage == self.candidate_stage:

            self.candidate_frames += 1

        else:

            self.candidate_stage = stage
            self.candidate_frames = 1

        if self.candidate_frames < self.stable_frames:
            return self.get_result(rep_completed)

        # Wait for the initial exercise position
        if self.state == "waiting_for_start":

            if stage == self.start_stage:
                self.state = "waiting_for_target"

        # Wait for the target exercise position
        elif self.state == "waiting_for_target":

            if stage == self.target_stage:
                self.state = "waiting_for_return"

        # Count a rep after returning to the initial position
        elif self.state == "waiting_for_return":

            if stage == self.start_stage:

                self.reps += 1
                rep_completed = True

                self.state = "waiting_for_target"

        return self.get_result(rep_completed)

    # Return the current repetition information
    def get_result(self, rep_completed=False):

        return {
            "exercise": self.exercise,
            "reps": self.reps,
            "state": self.state,
            "rep_completed": rep_completed
        }