import ctypes
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp

from actions.window_control import get_foreground_window, move_window
from gestures.fist import FistGesture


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
    fist_config = config["gestures"]["fist"]

    if not fist_config.get("enabled", False):
        print("Жест fist отключён в config.json.")
        return

    gesture = FistGesture(curl_ratio=fist_config["curl_ratio"])
    stable_frames_required = max(1, detection_config["stable_frames"])
    missing_frames_to_reset = max(1, detection_config["missing_frames_to_reset"])
    sensitivity = fist_config["sensitivity"]

    camera = cv2.VideoCapture(camera_config["index"])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config["width"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config["height"])

    if not camera.isOpened():
        print("Не удалось открыть камеру. Проверьте camera.index в config.json.")
        return

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    screen_width = ctypes.windll.user32.GetSystemMetrics(0)
    screen_height = ctypes.windll.user32.GetSystemMetrics(1)

    fist_frames = 0
    missing_frames = 0
    drag_window = None
    start_hand_position = None
    start_window_position = None
    target_title = ""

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

                fist_detected = False
                hand_position = None

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    fist_detected = gesture.detect(hand_landmarks)
                    hand_position = gesture.get_position(hand_landmarks)

                    if display_config["show_landmarks"]:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )

                if fist_detected:
                    fist_frames += 1
                    missing_frames = 0
                else:
                    fist_frames = 0
                    if drag_window is not None:
                        missing_frames += 1

                # Capture the currently active application once the fist is stable.
                if (
                    fist_frames >= stable_frames_required
                    and drag_window is None
                    and hand_position is not None
                ):
                    target = get_foreground_window()
                    if target is not None:
                        drag_window, rect, target_title = target
                        start_hand_position = hand_position
                        start_window_position = (rect.left, rect.top)
                        print(f"Перетаскивание окна: {target_title}")
                    else:
                        print("Не удалось выбрать активное окно. Сначала активируйте нужное окно.")

                # Move the captured window by the hand's displacement from the fist start.
                if drag_window is not None and fist_detected and hand_position is not None:
                    dx = (hand_position[0] - start_hand_position[0]) * screen_width * sensitivity
                    dy = (hand_position[1] - start_hand_position[1]) * screen_height * sensitivity
                    new_x = round(start_window_position[0] + dx)
                    new_y = round(start_window_position[1] + dy)

                    if not move_window(drag_window, new_x, new_y):
                        drag_window = None
                        target_title = ""

                # Release after the fist has been open or lost for enough frames.
                if drag_window is not None and missing_frames >= missing_frames_to_reset:
                    print(f"Перетаскивание завершено: {target_title}")
                    drag_window = None
                    start_hand_position = None
                    start_window_position = None
                    target_title = ""
                    missing_frames = 0

                if drag_window is not None:
                    status = f"DRAGGING: {target_title[:32]}"
                    status_color = (0, 255, 0)
                elif fist_detected:
                    status = "FIST: preparing..."
                    status_color = (0, 200, 255)
                else:
                    status = "Make a fist to grab active window"
                    status_color = (255, 255, 255)

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    status_color,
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
