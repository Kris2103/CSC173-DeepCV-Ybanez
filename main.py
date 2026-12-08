
import cv2
import time
import numpy as np

from datetime import datetime
from pathlib import Path

from src.pose_detector import PoseDetector
from src.angle_calculator import get_joint_angle


# Project directory
ROOT = Path(__file__).resolve().parent

# Landmark indices for each joint angle
# The middle landmark is where the angle is measured
JOINTS = {
    "Left Knee": (23, 25, 27),
    "Right Knee": (24, 26, 28),
    "Left Hip": (11, 23, 25),
    "Right Hip": (12, 24, 26),
    "Left Elbow": (11, 13, 15),
    "Right Elbow": (12, 14, 16),
    "Left Shoulder": (23, 11, 13),
    "Right Shoulder": (24, 12, 14)
}


def main():
    # Open the webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Unable to access webcam.")
        cap.release()
        return

    detector = None
    screenshot_time = None

    try:
        # Initialize the pose detection model
        detector = PoseDetector()

        # Create a window that keeps the original aspect ratio
        cv2.namedWindow(
            "Formly",
            cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO
        )

        print("Formly started successfully!")
        print("Press Q or ESC to exit.")
        print("Press S for a 5-second screenshot countdown.")

        # Variables for FPS and timestamps
        start_time = time.perf_counter()
        previous_time = start_time
        last_timestamp = -1

        while True:
            # Read frames from the webcam
            success, frame = cap.read()

            if not success:
                print("Error: Unable to read frame.")
                break

            # Flip the webcam like a mirror
            frame = cv2.flip(frame, 1)

            current_time = time.perf_counter()

            # Make sure the timestamp keeps increasing
            timestamp_ms = max(
                int((current_time - start_time) * 1000),
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            # Detect and draw body landmarks
            result = detector.detect(frame, timestamp_ms)
            frame = detector.draw_landmarks(frame, result)

            height, width = frame.shape[:2]

            # Calculate frames per second
            elapsed = current_time - previous_time
            fps = 1 / elapsed if elapsed > 0 else 0
            previous_time = current_time

            # Check if a pose is detected
            status = (
                "Pose detected"
                if result.pose_landmarks
                else "No pose detected"
            )

            # Calculate the eight joint angles
            angles = {}

            for name, (a, b, c) in JOINTS.items():
                angle = None

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]

                    angle = get_joint_angle(
                        landmarks, a, b, c,
                        width, height
                    )

                angles[name] = angle

            # Resize the preview without stretching it
            display_height = max(height, 480)

            if height < display_height:
                display_width = int(
                    width * display_height / height
                )

                frame = cv2.resize(
                    frame,
                    (display_width, display_height)
                )

            # Create a separate panel so the text
            # does not cover the person's body
            panel = np.full(
                (display_height, 320, 3),
                (35, 30, 40),
                dtype=np.uint8
            )

            # Display the application name and title
            cv2.putText(
                panel, "Formly",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9, (255, 255, 255), 2
            )

            cv2.putText(
                panel, "Joint Angle Detection",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (220, 180, 160), 1
            )

            # Display FPS and pose detection status
            cv2.putText(
                panel, f"FPS: {fps:.1f}",
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (100, 255, 100), 2
            )

            cv2.putText(
                panel, status,
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (220, 180, 160), 1
            )

            # Divider for the information panel
            cv2.line(
                panel,
                (20, 145),
                (300, 145),
                (90, 80, 100),
                1
            )

            # Display the calculated joint angles
            y_position = 175

            for name, angle in angles.items():

                # Show N/A if the angle cannot be calculated
                value = (
                    f"{angle:.1f} deg"
                    if angle is not None
                    else "N/A"
                )

                cv2.putText(
                    panel, name,
                    (20, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (255, 255, 255), 1
                )

                cv2.putText(
                    panel, value,
                    (215, y_position),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (220, 180, 160), 1
                )

                # Move to the next row
                y_position += 27

            # Display keyboard shortcuts
            cv2.putText(
                panel, "S: Capture screenshot",
                (20, display_height - 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (200, 200, 200), 1
            )

            cv2.putText(
                panel, "Q / ESC: Exit",
                (20, display_height - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (200, 200, 200), 1
            )

            # Combine the webcam and information panel
            display_frame = np.hstack((frame, panel))

            # Handle the screenshot countdown
            if screenshot_time is not None:

                remaining = (
                    screenshot_time - time.perf_counter()
                )

                if remaining > 0:
                    countdown = int(remaining) + 1

                    cv2.putText(
                        display_frame,
                        f"Screenshot in {countdown}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (100, 255, 255), 2
                    )

                else:
                    # Use a unique filename to avoid overwriting
                    filename = datetime.now().strftime(
                        "joint_angles_%Y%m%d_%H%M%S_%f.png"
                    )

                    output = ROOT / "images" / filename
                    output.parent.mkdir(exist_ok=True)

                    # Save the screenshot
                    if cv2.imwrite(
                        str(output), display_frame
                    ):
                        print(f"Screenshot saved: {filename}")
                    else:
                        print("Unable to save screenshot.")

                    # Reset the timer for the next screenshot
                    screenshot_time = None

            # Resize the output to fit the screen
            h, w = display_frame.shape[:2]

            scale = min(1000 / w, 650 / h, 1.0)

            preview = cv2.resize(
                display_frame,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA
            )

            # Show the final output
            cv2.imshow("Formly", preview)
            
            key = cv2.waitKey(1) & 0xFF

            # Press Q or ESC to exit
            if key in (ord("q"), ord("Q"), 27):
                break

            # Stop the program when the window is closed
            try:
                if cv2.getWindowProperty(
                    "Formly", cv2.WND_PROP_VISIBLE
                ) < 1:
                    break
            except cv2.error:
                break

            # Press S to start the screenshot countdown
            if key in (ord("s"), ord("S")):
                if screenshot_time is None:
                    screenshot_time = (
                        time.perf_counter() + 5
                    )

                    print("Screenshot countdown started!")

    # Allow the program to stop using Ctrl + C
    except KeyboardInterrupt:
        print("\nFormly closed.")

    finally:
        # Release the webcam and close the detector
        cap.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()

        print("Formly stopped.")


if __name__ == "__main__":
    main()