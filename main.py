
import cv2
import time

from src.pose_detector import PoseDetector


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Unable to access webcam.")
        return

    detector = None

    try:
        detector = PoseDetector()

        print("Formly started successfully!")
        print("Press Q to exit.")
        print("Press S to save a screenshot.")

        start_time = time.perf_counter()
        previous_time = start_time
        last_timestamp = -1

        while True:
            success, frame = cap.read()

            if not success:
                print("Error: Unable to read frame.")
                break

            frame = cv2.flip(frame, 1)

            current_time = time.perf_counter()

            timestamp_ms = int(
                (current_time - start_time) * 1000
            )

            timestamp_ms = max(
                timestamp_ms, last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            result = detector.detect(
                frame, timestamp_ms
            )

            frame = detector.draw_landmarks(
                frame, result
            )

            elapsed = current_time - previous_time
            fps = 1 / elapsed if elapsed > 0 else 0
            previous_time = current_time

            status = (
                "Pose detected"
                if result.pose_landmarks
                else "No pose detected"
            )

            cv2.putText(
                frame, "Formly - Pose Detection",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2
            )

            cv2.putText(
                frame, f"FPS: {fps:.1f}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (100, 255, 100), 2
            )

            cv2.putText(
                frame, status,
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (220, 180, 160), 2
            )

            cv2.imshow("Formly", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                cv2.imwrite(
                    "images/pose_detection.png", frame
                )
                print("Screenshot saved!")

    finally:
        cap.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()