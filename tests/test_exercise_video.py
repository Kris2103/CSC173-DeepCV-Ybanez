
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np


# Project directory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pose_detector import PoseDetector
from src.posture_analyzer import PostureAnalyzer
from src.repetition_counter import RepetitionCounter
from src.movement_analyzer import MovementAnalyzer, STABLE_FRAMES


def main():

    parser = argparse.ArgumentParser(
        description="Formly exercise video test"
    )

    parser.add_argument(
        "--exercise",
        choices=["squat", "shoulder"],
        required=True
    )

    parser.add_argument(
        "--video",
        required=True
    )

    args = parser.parse_args()

    video_path = ROOT / args.video

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error: Unable to open video.")
        cap.release()
        return

    detector = None

    analyzer = PostureAnalyzer()

    movement_analyzer = MovementAnalyzer()

    counter = RepetitionCounter(
        exercise=args.exercise,
        stable_frames=STABLE_FRAMES[args.exercise]
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    frame_count = 0
    detected_frames = 0
    valid_frames = 0
    last_timestamp = -1
    completed_video = False

    start_time = time.perf_counter()

    try:

        detector = PoseDetector()

        cv2.namedWindow(
            "Formly Exercise Test",
            cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
        )

        print("\nFORMLY EXERCISE VIDEO TEST")
        print("-" * 45)
        print("Exercise:", args.exercise)
        print("Video:", video_path.name)
        print("Press Q or ESC to exit.")

        while True:

            success, frame = cap.read()

            if not success:
                completed_video = True
                break

            timestamp_ms = max(
                int(frame_count / fps * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms
            frame_count += 1

            # Resize large frames
            height, width = frame.shape[:2]

            scale = min(
                640 / max(width, height), 1.0
            )

            if scale < 1.0:

                frame = cv2.resize(
                    frame,
                    (
                        max(1, int(width * scale)),
                        max(1, int(height * scale))
                    ),
                    interpolation=cv2.INTER_AREA
                )

            # Detect body landmarks
            result = detector.detect(
                frame, timestamp_ms
            )

            landmarks = None

            if result.pose_world_landmarks:

                landmarks = result.pose_world_landmarks[0]

                detected_frames += 1

            # Analyze the exercise posture
            analysis = analyzer.analyze(
                args.exercise, landmarks
            )

            if analysis["tracking_valid"]:
                valid_frames += 1

            # Get feedback status
            status = analyzer.get_feedback_status(
                analysis
            )

            # Analyze movement separately from posture feedback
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

            # Draw body landmarks
            frame = detector.draw_landmarks(
                frame, result
            )

            height, width = frame.shape[:2]

            display_height = max(height, 480)

            if height < display_height:

                frame = cv2.resize(
                    frame,
                    (
                        int(width * display_height / height),
                        display_height
                    )
                )

            # Create the information panel
            panel = np.full(
                (display_height, 400, 3),
                (35, 30, 40),
                dtype=np.uint8
            )

            def draw_text(text, y, size=0.55,
                          color=(255, 255, 255)):

                cv2.putText(
                    panel,
                    text,
                    (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    size,
                    color,
                    1,
                    cv2.LINE_AA
                )

            exercise_name = (
                "Bodyweight Squat"
                if args.exercise == "squat"
                else "Shoulder Press"
            )

            draw_text("Formly", 35, 0.9)
            draw_text(exercise_name, 65)

            draw_text(
                f"Repetitions: {counter.reps}",
                110, 0.85, (220, 180, 200)
            )

            draw_text(
                f"Movement: {movement['stage']}",
                150
            )

            angle = analysis["primary_angle"]

            angle_text = (
                f"{angle:.1f} deg"
                if angle is not None
                else "N/A"
            )

            draw_text(
                f"Primary angle: {angle_text}",
                180
            )

            status_color = (
                (100, 220, 100)
                if status == "No checked issue detected"
                else (100, 200, 255)
            )

            draw_text(
                status, 220, 0.5, status_color
            )

            # Display corrective feedback
            y = 260

            for message in analysis["feedback"]:

                words = message.split()
                line = ""

                for word in words:

                    candidate = (
                        f"{line} {word}".strip()
                    )

                    if len(candidate) > 36:

                        draw_text(line, y, 0.48)
                        y += 23
                        line = word

                    else:
                        line = candidate

                if line:
                    draw_text(line, y, 0.48)
                    y += 28

            draw_text(
                "Q / ESC: Exit",
                display_height - 25,
                0.45
            )

            display = np.hstack((frame, panel))

            h, w = display.shape[:2]

            scale = min(
                1000 / w, 650 / h, 1.0
            )

            preview = cv2.resize(
                display,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow(
                "Formly Exercise Test",
                preview
            )

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break

            try:

                if cv2.getWindowProperty(
                    "Formly Exercise Test",
                    cv2.WND_PROP_VISIBLE
                ) < 1:
                    break

            except cv2.error:
                break

    except KeyboardInterrupt:

        print("\nTest interrupted.")

    finally:

        cap.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - start_time

    detection_rate = (
        detected_frames / frame_count * 100
        if frame_count else 0
    )

    tracking_rate = (
        valid_frames / frame_count * 100
        if frame_count else 0
    )

    processing_fps = (
        frame_count / elapsed
        if elapsed > 0 else 0
    )

    print("\nVIDEO TEST SUMMARY")
    print("-" * 45)

    print("Exercise:", args.exercise)
    print("Video:", video_path.name)
    print("Reached end of video:", completed_video)
    print("Processed frames:", frame_count)
    print("Detected frames:", detected_frames)
    print("Valid tracking frames:", valid_frames)
    print(f"Pose detection rate: {detection_rate:.2f}%")
    print(f"Valid tracking rate: {tracking_rate:.2f}%")
    print("Counted repetitions:", counter.reps)
    print(f"Processing FPS: {processing_fps:.2f}")
    print(f"Processing time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()