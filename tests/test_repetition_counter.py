
import unittest

from src.repetition_counter import RepetitionCounter


class TestRepetitionCounter(unittest.TestCase):

    # Simulate exercise movement stages
    def run_sequence(self, counter, stages):

        for stage in stages:

            counter.update({
                "exercise": counter.exercise,
                "stage": stage,
                "tracking_valid": stage != "unknown"
            })

        return counter.reps

    # Test squat repetitions
    def test_squat_repetitions(self):

        cases = [
            (["standing", "middle", "bottom",
              "middle", "standing"], 1),

            (["standing", "bottom", "standing",
              "bottom", "standing"], 2),

            (["standing", "middle", "standing"], 0),

            (["standing"] * 10, 0),

            (["bottom", "standing"], 0)
        ]

        for stages, expected in cases:

            with self.subTest(stages=stages):

                counter = RepetitionCounter(
                    "squat", stable_frames=1
                )

                self.assertEqual(
                    self.run_sequence(counter, stages),
                    expected
                )

    # Test shoulder press repetitions
    def test_shoulder_repetitions(self):

        cases = [
            (["starting", "middle", "overhead",
              "middle", "starting"], 1),

            (["starting", "overhead", "starting",
              "overhead", "starting"], 2),

            (["starting", "middle", "starting"], 0),

            (["starting"] + ["overhead"] * 10 +
             ["starting"], 1)
        ]

        for stages, expected in cases:

            with self.subTest(stages=stages):

                counter = RepetitionCounter(
                    "shoulder", stable_frames=1
                )

                self.assertEqual(
                    self.run_sequence(counter, stages),
                    expected
                )

    # Test stable squat movement
    def test_stable_squat(self):

        counter = RepetitionCounter("squat")

        stages = (
            ["standing"] * 3 +
            ["bottom"] * 3 +
            ["standing"] * 3
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 1
        )

    # Test unstable bottom detection
    def test_unstable_bottom(self):

        counter = RepetitionCounter("squat")

        stages = (
            ["standing"] * 3 +
            ["bottom"] +
            ["standing"] * 3
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 0
        )

    # Test unstable starting position
    def test_unstable_start(self):

        counter = RepetitionCounter("squat")

        stages = (
            ["standing"] +
            ["bottom"] * 3 +
            ["standing"] * 3
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 0
        )

    # Test brief tracking loss
    def test_brief_tracking_loss(self):

        counter = RepetitionCounter("squat")

        stages = (
            ["standing"] * 3 +
            ["bottom"] * 3 +
            ["unknown"] * 2 +
            ["standing"] * 3
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 1
        )

    # Test prolonged tracking loss
    def test_prolonged_tracking_loss(self):

        counter = RepetitionCounter("squat")

        stages = (
            ["standing"] * 3 +
            ["bottom"] * 3 +
            ["unknown"] * 10 +
            ["standing"] * 3
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 0
        )

    # Test preservation of completed repetitions
    def test_preserve_completed_reps(self):

        counter = RepetitionCounter("squat")

        stages = (
            ["standing"] * 3 +
            ["bottom"] * 3 +
            ["standing"] * 3 +
            ["unknown"] * 10
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 1
        )

    # Test stable shoulder press
    def test_stable_shoulder_press(self):

        counter = RepetitionCounter("shoulder")

        stages = (
            ["starting"] * 3 +
            ["overhead"] * 3 +
            ["starting"] * 3
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 1
        )

    # Test unstable overhead detection
    def test_unstable_overhead(self):

        counter = RepetitionCounter("shoulder")

        stages = (
            ["starting"] * 3 +
            ["overhead"] +
            ["starting"] * 3
        )

        self.assertEqual(
            self.run_sequence(counter, stages), 0
        )

    # Test counter reset
    def test_reset(self):

        counter = RepetitionCounter(
            "squat", stable_frames=1
        )

        self.run_sequence(
            counter,
            ["standing", "bottom", "standing"]
        )

        counter.reset()

        self.assertEqual(counter.reps, 0)

        self.assertEqual(
            counter.state, "waiting_for_start"
        )

    # Test changing exercises
    def test_change_exercise(self):

        counter = RepetitionCounter(
            "squat", stable_frames=1
        )

        self.run_sequence(
            counter,
            ["standing", "bottom", "standing"]
        )

        counter.set_exercise("shoulder")

        self.assertEqual(counter.reps, 0)
        self.assertEqual(counter.exercise, "shoulder")
        self.assertEqual(counter.start_stage, "starting")
        self.assertEqual(counter.target_stage, "overhead")

    # Test unsupported exercise
    def test_unsupported_exercise(self):

        with self.assertRaises(ValueError):
            RepetitionCounter("running")

    # Test mismatched exercise
    def test_mismatched_exercise(self):

        counter = RepetitionCounter("squat")

        with self.assertRaises(ValueError):

            counter.update({
                "exercise": "shoulder",
                "stage": "starting",
                "tracking_valid": True
            })

    # Test invalid frame settings
    def test_invalid_frame_settings(self):

        with self.assertRaises(ValueError):
            RepetitionCounter(stable_frames=0)

        with self.assertRaises(ValueError):
            RepetitionCounter(max_missing_frames=0)


if __name__ == "__main__":
    unittest.main()