import argparse
import cv2
import time
import math
import numpy as np

from collections import deque
from datetime import datetime
from pathlib import Path

from src.pose_detector import PoseDetector
from src.posture_analyzer import PostureAnalyzer
from src.movement_analyzer import MovementAnalyzer, STABLE_FRAMES
from src.repetition_counter import RepetitionCounter
from src.posture_classifier import PostureClassifier


# Project directory
ROOT = Path(__file__).resolve().parent

# Exercise names
EXERCISES = {
    "squat": "Bodyweight Squat",
    "shoulder": "Standing Shoulder Press"
}

# Joint names
JOINTS = [
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_elbow",
    "right_elbow",
    "left_shoulder",
    "right_shoulder"
]

# Feature extraction settings
SAMPLE_FPS = 10
WINDOW_SECONDS = 10
MIN_SAMPLES = 50

# Interface colors in BGR format
BACKGROUND = (35, 30, 40)
LAVENDER = (235, 205, 220)
WHITE = (255, 255, 255)
GREEN = (150, 230, 170)
YELLOW = (100, 220, 255)
GRAY = (190, 180, 195)
DIVIDER = (90, 80, 100)

FONT = cv2.FONT_HERSHEY_SIMPLEX


# Store joint angles for MLP classification
class FeatureBuffer:

    def __init__(self, max_samples=None):

        self.max_samples = max_samples
        self.reset()

    def reset(self):

        self.samples = {
            joint: deque(maxlen=self.max_samples)
            for joint in JOINTS
        }

        self.sample_count = 0

    def add(self, angles):

        for joint in JOINTS:

            angle = angles.get(joint)

            if angle is None or not np.isfinite(angle):
                angle = np.nan

            self.samples[joint].append(angle)

        self.sample_count += 1

    def get_features(self):

        features = {}

        for joint in JOINTS:

            values = np.asarray(
                self.samples[joint],
                dtype=float
            )

            # Remove missing joint angles
            values = values[np.isfinite(values)]

            if len(values) == 0:

                statistics = {
                    "min": np.nan,
                    "max": np.nan,
                    "mean": np.nan,
                    "std": np.nan,
                    "range": np.nan
                }

            else:

                statistics = {
                    "min": np.min(values),
                    "max": np.max(values),
                    "mean": np.mean(values),
                    "std": np.std(values),
                    "range": np.max(values) - np.min(values)
                }

            for name, value in statistics.items():

                features[f"{joint}_{name}"] = value

        return features

    @property
    def valid_sample_count(self):

        # Count samples containing usable joint angles
        return sum(
            any(np.isfinite(value) for value in sample)
            for sample in zip(*self.samples.values())
        )

    def classify(self, classifier):

        # Require enough usable samples for live predictions
        if self.max_samples is not None:
            if self.valid_sample_count < MIN_SAMPLES:
                return None

        features = self.get_features()

        if not any(
            np.isfinite(value)
            for value in features.values()
        ):
            return None

        return classifier.classify(features)


# Resize frames before pose detection
def resize_frame(frame, max_size=640):

    height, width = frame.shape[:2]

    scale = min(
        max_size / max(height, width),
        1.0
    )

    if scale < 1:

        frame = cv2.resize(
            frame,
            (
                max(1, int(width * scale)),
                max(1, int(height * scale))
            ),
            interpolation=cv2.INTER_AREA
        )

    return frame


# Display text inside the information panel
def draw_text(
    panel, text, x, y,
    scale=0.5, color=WHITE, thickness=1
):

    cv2.putText(
        panel,
        str(text),
        (x, y),
        FONT,
        scale,
        color,
        thickness,
        cv2.LINE_AA
    )


# Draw a horizontal divider
def draw_divider(panel, y):

    cv2.line(
        panel,
        (20, y),
        (panel.shape[1] - 20, y),
        DIVIDER,
        1
    )


# Wrap longer feedback messages
def wrap_text(text, max_width, scale=0.45):

    lines = []
    current_line = ""

    for word in text.split():

        candidate = (
            f"{current_line} {word}".strip()
        )

        width = cv2.getTextSize(
            candidate, FONT, scale, 1
        )[0][0]

        if width > max_width and current_line:

            lines.append(current_line)
            current_line = word

        else:

            current_line = candidate

    if current_line:
        lines.append(current_line)

    return lines


# Create the information panel
def create_panel(
    height,
    exercise,
    fps,
    pose_detected,
    analysis,
    movement,
    rep_result,
    feedback_status,
    prediction,
    sample_count,
    video_mode
):

    panel_width = 400

    panel = np.full(
        (height, panel_width, 3),
        BACKGROUND,
        dtype=np.uint8
    )

    # Application title
    draw_text(
        panel, "Formly",
        20, 35, 1.0, LAVENDER, 2
    )

    draw_text(
        panel, "Exercise Posture Detection",
        20, 60, 0.55, GRAY
    )

    draw_divider(panel, 75)

    # Tracking information
    draw_text(
        panel, f"FPS: {fps:.1f}",
        20, 100, 0.55, GREEN
    )

    pose_status = (
        "Pose detected"
        if pose_detected
        else "No pose detected"
    )

    draw_text(
        panel,
        pose_status,
        180, 100, 0.5,
        GREEN if pose_detected else YELLOW
    )

    # Selected exercise
    draw_text(
        panel, EXERCISES[exercise],
        20, 130, 0.65, LAVENDER, 2
    )

    # Repetition count
    draw_text(
        panel, "REPETITIONS",
        20, 160, 0.45, GRAY
    )

    draw_text(
        panel,
        f"{rep_result['reps']:02d}",
        20, 207, 1.6, WHITE, 3
    )

    draw_text(
        panel,
        f"Movement: {movement['stage'].title()}",
        120, 185, 0.5, LAVENDER
    )

    draw_divider(panel, 225)

    # Rule-based posture feedback
    draw_text(
        panel, "POSTURE FEEDBACK",
        20, 250, 0.45, GRAY
    )

    feedback_color = (
        GREEN
        if feedback_status == "No checked issue detected"
        else YELLOW
    )

    draw_text(
        panel, feedback_status,
        20, 275, 0.55, feedback_color
    )

    y = 300

    feedback_lines = []

    for message in analysis.get("feedback", []):

        feedback_lines.extend(
            wrap_text(
                message,
                panel_width - 40
            )
        )

    # Limit the feedback area to avoid overlapping text
    for line in feedback_lines[:4]:

        draw_text(
            panel, line,
            20, y, 0.45, WHITE
        )

        y += 20

    draw_divider(panel, 385)

    # MLP classification
    mlp_title = (
        "MLP - FULL VIDEO AT END"
        if video_mode
        else "MLP - EXPERIMENTAL LIVE"
    )

    draw_text(
        panel, mlp_title,
        20, 410, 0.45, GRAY
    )

    if video_mode:

        draw_text(
            panel,
            "Collecting full-video features...",
            20, 440, 0.5, LAVENDER
        )

    elif not analysis["tracking_valid"]:

        draw_text(
            panel, "Tracking unavailable",
            20, 440, 0.55, YELLOW
        )

    elif prediction is None:

        draw_text(
            panel, "Collecting movement data...",
            20, 440, 0.5, LAVENDER
        )

        draw_text(
            panel,
            f"Samples: {min(sample_count, MIN_SAMPLES)}"
            f" / {MIN_SAMPLES}",
            20, 465, 0.45, GRAY
        )

    else:

        label = prediction["label"]

        color = (
            GREEN
            if label == "Good Form"
            else YELLOW
        )

        draw_text(
            panel,
            f"Model: {label}",
            20, 440, 0.65, color, 2
        )

        probability = prediction[
            "bad_form_probability"
        ] * 100

        draw_text(
            panel,
            f"Bad-form score: {probability:.1f}%",
            20, 465, 0.45, GRAY
        )

    draw_divider(panel, 480)

    # Joint angle information
    draw_text(
        panel, "3D JOINT ANGLES",
        20, 505, 0.45, GRAY
    )

    y = 532

    for joint in JOINTS:

        angle = analysis["angles"].get(joint)

        name = joint.replace("_", " ").title()

        value = (
            f"{angle:.1f} deg"
            if angle is not None
            else "N/A"
        )

        draw_text(
            panel, name,
            20, y, 0.5, WHITE
        )

        draw_text(
            panel, value,
            280, y, 0.5, LAVENDER
        )

        y += 25

    draw_divider(panel, 725)

    # Keyboard controls
    if video_mode:

        draw_text(
            panel, "Recorded video mode",
            20, 750, 0.45, GRAY
        )

    else:

        draw_text(
            panel, "1: Squat  |  2: Shoulder Press",
            20, 750, 0.45, GRAY
        )

    draw_text(
        panel, "R: Reset session  |  S: Screenshot",
        20, 775, 0.45, GRAY
    )

    draw_text(
        panel, "Q / ESC: Exit",
        20, 800, 0.45, GRAY
    )

    return panel


# Print the final session results
def print_summary(
    exercise,
    counter,
    total_frames,
    detected_frames,
    valid_frames,
    elapsed,
    prediction=None
):

    detection_rate = (
        detected_frames / total_frames * 100
        if total_frames else 0
    )

    tracking_rate = (
        valid_frames / total_frames * 100
        if total_frames else 0
    )

    processing_fps = (
        total_frames / elapsed
        if elapsed > 0 else 0
    )

    print("\nFORMLY SESSION SUMMARY")
    print("-" * 45)

    print(f"Exercise: {EXERCISES[exercise]}")
    print(f"Repetitions: {counter.reps}")
    print(f"Processed frames: {total_frames}")
    print(f"Detected frames: {detected_frames}")
    print(f"Valid tracking frames: {valid_frames}")
    print(f"Pose detection rate: {detection_rate:.2f}%")
    print(f"Valid tracking rate: {tracking_rate:.2f}%")
    print(f"Processing FPS: {processing_fps:.2f}")
    print(f"Session time: {elapsed:.2f}s")

    if prediction is not None:

        print(f"MLP prediction: {prediction['label']}")

        score = prediction["bad_form_probability"]

        print(f"Bad-form score: {score * 100:.2f}%")

    print("-" * 45)


def main():

    # Command-line options
    parser = argparse.ArgumentParser(
        description="Formly Exercise Posture Detection"
    )

    parser.add_argument(
        "--exercise",
        choices=["squat", "shoulder"],
        default="squat"
    )

    parser.add_argument(
        "--video",
        type=str,
        default=None
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=0
    )

    args = parser.parse_args()

    exercise = args.exercise
    video_mode = args.video is not None

    source = args.video if video_mode else args.camera

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():

        print("Error: Unable to open video source.")
        cap.release()
        return

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30

    detector = None
    screenshot_time = None

    try:

        # Initialize the system components
        detector = PoseDetector()
        analyzer = PostureAnalyzer()
        movement_analyzer = MovementAnalyzer()
        classifier = PostureClassifier()

        counter = RepetitionCounter(
            exercise=exercise,
            stable_frames=STABLE_FRAMES[exercise]
        )

        # Full-video features for recorded videos
        # Rolling features for experimental webcam use
        feature_buffer = FeatureBuffer(
            max_samples=(
                None
                if video_mode
                else SAMPLE_FPS * WINDOW_SECONDS
            )
        )

        prediction = None

        # Initialize session information
        start_time = time.perf_counter()
        session_start = start_time
        previous_time = start_time

        last_timestamp = -1
        next_sample_time = 0.0
        last_prediction_time = -1

        total_frames = 0
        detected_frames = 0
        valid_frames = 0

        frame_index = 0
        reached_end = False
        full_video_session = True

        sample_interval = 1 / SAMPLE_FPS

        # Create the application window
        cv2.namedWindow(
            "Formly",
            cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
        )

        print("\nFormly started successfully!")
        print(f"Exercise: {EXERCISES[exercise]}")

        print(
            "Mode: Recorded video"
            if video_mode
            else "Mode: Webcam"
        )

        if not video_mode:

            print("1: Bodyweight Squat")
            print("2: Standing Shoulder Press")

        print("R: Reset session")
        print("S: Capture screenshot")
        print("Q or ESC: Exit")

        while True:

            success, frame = cap.read()

            if not success:

                if video_mode:

                    reached_end = True
                    print("End of video reached.")

                else:

                    print("Unable to read webcam frame.")

                break

            current_time = time.perf_counter()

            # Mirror webcam frames only
            if not video_mode:

                frame = cv2.flip(frame, 1)

            # Match the training image size
            frame = resize_frame(frame)

            # Use source timestamps for recorded videos
            if video_mode:

                source_time = frame_index / source_fps

            else:

                source_time = current_time - start_time

            timestamp_ms = max(
                int(source_time * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            # Calculate processing FPS
            elapsed = current_time - previous_time

            fps = (
                1 / elapsed
                if elapsed > 0
                else 0
            )

            previous_time = current_time

            # Detect body landmarks
            result = detector.detect(
                frame, timestamp_ms
            )

            frame = detector.draw_landmarks(
                frame, result
            )

            pose_detected = bool(
                result.pose_landmarks
            )

            landmarks = (
                result.pose_world_landmarks[0]
                if result.pose_world_landmarks
                else None
            )

            # Analyze posture using 3D joint angles
            analysis = analyzer.analyze(
                exercise,
                landmarks
            )

            # Analyze movement independently
            movement = movement_analyzer.analyze(
                analysis
            )

            # Update repetition counter
            rep_result = counter.update(movement)

            if rep_result["rep_completed"]:

                print(
                    f"Repetition completed: "
                    f"{rep_result['reps']}"
                )

            # Obtain rule-based feedback status
            feedback_status = (
                analyzer.get_feedback_status(analysis)
            )

            # Check shoulder visibility as well as elbows
            if exercise == "shoulder":

                shoulder_joints = [
                    "left_shoulder",
                    "right_shoulder",
                    "left_elbow",
                    "right_elbow"
                ]

                if analysis["tracking_valid"]:

                    if any(
                        analysis["angles"].get(joint)
                        is None
                        for joint in shoulder_joints
                    ):

                        feedback_status = "Limited visibility"

            # Update tracking statistics
            total_frames += 1

            if pose_detected:
                detected_frames += 1

            if analysis["tracking_valid"]:
                valid_frames += 1

            # Sample features using scheduled intervals
            if source_time + 1e-9 >= next_sample_time:

                feature_buffer.add(analysis["angles"])

                next_sample_time += sample_interval

                # Skip unavailable frames without duplicating samples
                while next_sample_time <= source_time + 1e-9:
                    next_sample_time += sample_interval

            # Update experimental live classification
            if not video_mode:

                if not analysis["tracking_valid"]:

                    prediction = None

                elif (
                    last_prediction_time < 0
                    or source_time - last_prediction_time
                    >= 1.0
                ):

                    prediction = feature_buffer.classify(
                        classifier
                    )

                    last_prediction_time = source_time

            # Resize the preview without stretching it
            height, width = frame.shape[:2]

            display_height = max(height, 825)

            display_width = int(
                width * display_height / height
            )

            frame = cv2.resize(
                frame,
                (display_width, display_height)
            )

            # Create the information panel
            panel = create_panel(
                display_height,
                exercise,
                fps,
                pose_detected,
                analysis,
                movement,
                rep_result,
                feedback_status,
                prediction,
                feature_buffer.valid_sample_count,
                video_mode
            )

            display_frame = np.hstack(
                (frame, panel)
            )

            # Screenshot countdown
            if screenshot_time is not None:

                remaining = (
                    screenshot_time
                    - time.perf_counter()
                )

                if remaining > 0:

                    countdown = math.ceil(remaining)

                    draw_text(
                        display_frame,
                        f"Screenshot in {countdown}",
                        20, 40, 0.8, YELLOW, 2
                    )

                else:

                    filename = datetime.now().strftime(
                        "formly_%Y%m%d_%H%M%S_%f.png"
                    )

                    output = ROOT / "images" / filename

                    output.parent.mkdir(exist_ok=True)

                    if cv2.imwrite(
                        str(output),
                        display_frame
                    ):

                        print(
                            f"Screenshot saved: {filename}"
                        )

                    else:

                        print("Unable to save screenshot.")

                    screenshot_time = None

            # Fit the application window on screen
            h, w = display_frame.shape[:2]

            scale = min(
                1280 / w,
                800 / h,
                1.0
            )

            preview = cv2.resize(
                display_frame,
                (
                    max(1, int(w * scale)),
                    max(1, int(h * scale))
                ),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow("Formly", preview)

            frame_index += 1

            key = cv2.waitKey(1) & 0xFF

            # Exit the application
            if key in (ord("q"), ord("Q"), 27):

                break

            # Detect window closing
            try:

                if cv2.getWindowProperty(
                    "Formly",
                    cv2.WND_PROP_VISIBLE
                ) < 1:

                    break

            except cv2.error:

                break

            # Exercise selection for webcam mode
            new_exercise = exercise

            if not video_mode:

                if key == ord("1"):
                    new_exercise = "squat"

                elif key == ord("2"):
                    new_exercise = "shoulder"

            # Reset session when changing exercise
            reset_requested = (
                key in (ord("r"), ord("R"))
                or new_exercise != exercise
            )

            if reset_requested:

                exercise = new_exercise

                counter = RepetitionCounter(
                    exercise=exercise,
                    stable_frames=STABLE_FRAMES[exercise]
                )

                feature_buffer.reset()

                prediction = None
                next_sample_time = source_time + sample_interval
                last_prediction_time = -1
                screenshot_time = None

                total_frames = 0
                detected_frames = 0
                valid_frames = 0

                session_start = time.perf_counter()

                if video_mode:
                    full_video_session = False

                print(
                    f"Session reset: "
                    f"{EXERCISES[exercise]}"
                )

            # Start screenshot countdown
            if key in (ord("s"), ord("S")):

                if screenshot_time is None:

                    screenshot_time = (
                        time.perf_counter() + 5
                    )

                    print("Screenshot countdown started!")

        # Classify the complete recorded video
        final_prediction = None

        if (
            video_mode
            and reached_end
            and full_video_session
        ):

            final_prediction = feature_buffer.classify(
                classifier
            )

        elif video_mode:

            print(
                "Full-video classification skipped "
                "because the session was interrupted "
                "or reset."
            )

        session_elapsed = (
            time.perf_counter() - session_start
        )

        print_summary(
            exercise,
            counter,
            total_frames,
            detected_frames,
            valid_frames,
            session_elapsed,
            final_prediction
        )

    except KeyboardInterrupt:

        print("\nFormly closed.")

    finally:

        # Release system resources
        cap.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()

        print("Formly stopped.")


if __name__ == "__main__":
    main()