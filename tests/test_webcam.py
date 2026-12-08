
import cv2


def main():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Error: Unable to access webcam.")
        return

    print("Webcam opened successfully!")
    print("Press Q to close the camera.")

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                print("Error: Unable to read frame.")
                break

            cv2.imshow("Formly - Webcam Test", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()