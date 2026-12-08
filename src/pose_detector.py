
import cv2
import mediapipe as mp

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "pose_landmarker_lite.task"


class PoseDetector:

    def __init__(self):
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(MODEL_PATH)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.detector = vision.PoseLandmarker.create_from_options(
            options
        )

    def detect(self, frame, timestamp_ms):
        rgb_frame = cv2.cvtColor(
            frame, cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        result = self.detector.detect_for_video(
            mp_image, timestamp_ms
        )

        return result

    def draw_landmarks(self, frame, result):
        height, width = frame.shape[:2]

        connections = [
            (11, 12),
            (11, 13), (13, 15),
            (12, 14), (14, 16),
            (11, 23), (12, 24),
            (23, 24),
            (23, 25), (25, 27),
            (24, 26), (26, 28),
            (27, 29), (29, 31), (27, 31),
            (28, 30), (30, 32), (28, 32)
        ]

        for landmarks in result.pose_landmarks:

            for start, end in connections:
                a = landmarks[start]
                b = landmarks[end]

                if a.visibility < 0.5 or b.visibility < 0.5:
                    continue

                point_a = (
                    int(a.x * width),
                    int(a.y * height)
                )

                point_b = (
                    int(b.x * width),
                    int(b.y * height)
                )

                cv2.line(
                    frame, point_a, point_b,
                    (220, 180, 160), 2
                )

            for landmark in landmarks:
                if landmark.visibility < 0.5:
                    continue

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame, (x, y), 4,
                    (255, 255, 255), -1
                )

        return frame

    def close(self):
        self.detector.close()