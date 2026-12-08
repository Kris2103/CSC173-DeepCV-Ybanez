
import cv2
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pose_detector import PoseDetector


def main():
    video_path = (
        ROOT / "dataset" / "squat" / "good" / "side"
        / "subject_002_squat_good_side.mp4"
    )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print("Error: Unable to open video.")
        return

    detector = None

    try:
        detector = PoseDetector()

        fps = cap.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            fps = 30

        frame_number = 0
        detected_frames = 0
        last_timestamp = -1

        print("Testing recorded squat video.")
        print("Press Q to exit.")
        print("Press S to save a screenshot.")

        while True:
            success, frame = cap.read()

            if not success:
                break

            timestamp_ms = max(
                int(frame_number * 1000 / fps),
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            result = detector.detect(frame, timestamp_ms)

            frame = detector.draw_landmarks(frame, result)

            frame_number += 1

            if result.pose_landmarks:
                detected_frames += 1

            cv2.putText(
                frame,
                "Formly - Recorded Video Test",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 255), 2
            )

            # Resize the preview to fit the screen
            height, width = frame.shape[:2]

            max_width = 1000
            max_height = 650

            scale = min(
                max_width / width,
                max_height / height,
                1.0
            )

            display_frame = cv2.resize(
                frame,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA
            )

            cv2.imshow("Formly - Video Test", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                output = ROOT / "images" / "video_pose_detection.png"

                if cv2.imwrite(str(output), frame):
                    print("Screenshot saved!")

        print("\nVIDEO TEST RESULTS")
        print("Processed frames:", frame_number)
        print("Frames with detected pose:", detected_frames)

        if frame_number > 0:
            detection_rate = detected_frames / frame_number * 100
            print(f"Pose detection rate: {detection_rate:.2f}%")

    finally:
        cap.release()

        if detector is not None:
            detector.close()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()