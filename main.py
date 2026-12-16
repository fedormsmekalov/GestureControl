import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp

from actions.applications import open_notepad
from gestures.open_palm import OpenPalmGesture


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "config.json"


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def main() -> None:
    try:
        config = load_config()
    except (OSError, json.JSONDecodeError) as error:
        print(f"Не удалось прочитать config.json: {error}")
        return

    camera_config = config["camera"]
    display_config = config["display"]
    detection_config = config["detection"]
    open_palm_config = config["gestures"]["open_palm"]

    if not open_palm_config.get("enabled", False):
        print("Жест open_palm отключён в config.json.")
        return

    gesture = OpenPalmGesture(
        thumb_min_distance=open_palm_config["thumb_min_distance"]
    )

    stable_frames_required = max(1, detection_config["stable_frames"])
    missing_frames_to_reset = max(1, detection_config["missing_frames_to_reset"])

    camera = cv2.VideoCapture(camera_config["index"])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config["width"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config["height"])

    if not camera.isOpened():
        print("Не удалось открыть камеру. Проверьте camera.index в config.json.")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    detected_frames = 0
    missing_frames = 0
    gesture_is_active = False

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=detection_config["model_complexity"],
            min_detection_confidence=detection_config["min_detection_confidence"],
            min_tracking_confidence=detection_config["min_tracking_confidence"],
        ) as hands:
            while True:
                success, frame = camera.read()
                if not success:
                    print("Не удалось получить кадр с камеры.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb_frame)

                gesture_detected = False

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    gesture_detected = gesture.detect(hand_landmarks)

                    if display_config["show_landmarks"]:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )

                if gesture_detected:
                    detected_frames += 1
                    missing_frames = 0
                else:
                    detected_frames = 0
                    missing_frames += 1

                # Require several consecutive frames to avoid accidental triggers.
                if detected_frames >= stable_frames_required and not gesture_is_active:
                    gesture_is_active = True
                    action_name = open_palm_config.get("action")

                    if action_name == "open_notepad":
                        try:
                            open_notepad()
                            print("Открытая ладонь: запущен Блокнот.")
                        except OSError as error:
                            print(f"Не удалось запустить Блокнот: {error}")
                    else:
                        print(f"Неизвестное действие: {action_name}")

                # A short tracking dropout does not re-arm the gesture.
                if missing_frames >= missing_frames_to_reset:
                    gesture_is_active = False

                status = "OPEN PALM" if gesture_is_active else "Show an open palm"
                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0) if gesture_is_active else (255, 255, 255),
                    2,
                )

                cv2.imshow(display_config["window_name"], frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGestureControl остановлен.")
        sys.exit(0)
