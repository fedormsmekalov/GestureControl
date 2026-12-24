"""GestureControl application entry point."""
import ctypes
import json
import sys

import cv2
import mediapipe as mp

from core.config import load_config
from gestures.snap import FingerSnapGesture
from gestures.fist import FistGesture
from gestures.scroll import update_scroll_gesture
from actions.window_switcher import WindowSwitcher
from ui.virtual_keyboard import VirtualKeyboard
from input.mouse import update_mouse_controls, release_mouse_buttons


def main() -> None:
    try:
        config = load_config()
    except (OSError, json.JSONDecodeError) as error:
        print(f"Не удалось прочитать config.json: {error}")
        return

    camera_config = config["camera"]
    display_config = config["display"]
    detection_config = config["detection"]
    snap_gesture = FingerSnapGesture()
    left_fist_gesture = FistGesture()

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

    mouse_state = {"left": False, "right": False}
    left_keyboard_state = {"left": False, "right": False, "key_pinch": False}
    cursor_state = {"x": None, "y": None}
    left_cursor_state = {"x": None, "y": None}
    scroll_gesture_state = {
        "candidate": None, "frames": 0, "direction": None,
        "started_at": None, "last_time": None, "wheel_remainder": 0.0,
    }
    try:
        keyboard = VirtualKeyboard(screen_width, screen_height)
        print("Виртуальная клавиатура инициализирована. Нажмите K в окне камеры для проверки.")
    except Exception as error:
        keyboard = None
        print(f"Не удалось создать виртуальную клавиатуру: {type(error).__name__}: {error}")

    try:
        window_switcher = WindowSwitcher()
        print("Переключатель окон готов: левый кулак открывает, движение выбирает, раскрытая ладонь подтверждает.")
    except Exception as error:
        window_switcher = None
        print(f"Не удалось создать переключатель окон: {type(error).__name__}: {error}")

    try:
        with mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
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

                snap_detected = False
                fist_event = None
                left_hand_present = False
                right_hand_present = False

                if results.multi_hand_landmarks:
                    for hand_index, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        handedness = results.multi_handedness[hand_index].classification[0].label
                        if handedness == "Left":
                            left_hand_present = True
                            thumb = hand_landmarks.landmark[4]
                            left_x = int(max(0, min(screen_width - 1, (0.5 + (thumb.x - 0.5) * 2.0) * screen_width)))
                            left_y = int(max(0, min(screen_height - 1, (0.5 + (thumb.y - 0.5) * 2.0) * screen_height)))
                            if keyboard is not None:
                                keyboard.update_pointer(left_x, left_y, "left")
                            # The virtual keyboard has priority: the left fist
                            # cannot open or operate the window picker while it is visible.
                            if keyboard is not None and keyboard.visible:
                                left_fist_gesture.reset()
                                if window_switcher is not None and window_switcher.visible:
                                    window_switcher.cancel()
                                update_mouse_controls(
                                    hand_landmarks,
                                    screen_width,
                                    screen_height,
                                    left_keyboard_state,
                                    left_cursor_state,
                                    keyboard,
                                    keyboard_only=True,
                                    pointer_id="left",
                                )
                            else:
                                fist_event = left_fist_gesture.update(hand_landmarks)
                                if window_switcher is not None and window_switcher.visible:
                                    if left_fist_gesture.closed:
                                        window_switcher.update_selection(hand_landmarks)
                        elif handedness == "Right":
                            # Cursor, clicks, keyboard toggle and finger snap use the right hand.
                            right_hand_present = True
                            update_mouse_controls(
                                hand_landmarks,
                                screen_width,
                                screen_height,
                                mouse_state,
                                cursor_state,
                                keyboard,
                                keyboard_only=False,
                                pointer_id="right",
                            )
                            snap_detected = snap_gesture.detect(hand_landmarks)
                            if not (keyboard is not None and keyboard.visible) and not (
                                window_switcher is not None and window_switcher.visible
                            ):
                                scroll_direction = update_scroll_gesture(
                                    hand_landmarks, scroll_gesture_state
                                )
                                if scroll_direction:
                                    print(
                                        "Прокрутка вверх." if scroll_direction == "up"
                                        else "Прокрутка вниз."
                                    )
                            else:
                                scroll_gesture_state.update(
                                    candidate=None, frames=0, direction=None,
                                    started_at=None, last_time=None, wheel_remainder=0.0,
                                )

                        if display_config["show_landmarks"]:
                            mp_drawing.draw_landmarks(
                                frame,
                                hand_landmarks,
                                mp_hands.HAND_CONNECTIONS,
                            )

                if not right_hand_present:
                    scroll_gesture_state.update(
                        candidate=None, frames=0, direction=None,
                        started_at=None, last_time=None, wheel_remainder=0.0,
                    )

                if not left_hand_present:
                    if keyboard is not None:
                        keyboard.hide_left_pointer()
                    left_fist_gesture.reset()
                    if window_switcher is not None and window_switcher.visible:
                        # Losing tracking must never accidentally confirm a window.
                        window_switcher.cancel()

                if window_switcher is not None and not (keyboard is not None and keyboard.visible):
                    if fist_event == "closed" and not window_switcher.visible:
                        if window_switcher.open():
                            print("Выбор окна открыт.")
                    elif fist_event == "opened" and window_switcher.visible:
                        window_switcher.confirm()
                        print("Окно выбрано.")

                # A detected finger snap on the right hand toggles the keyboard.
                if snap_detected and right_hand_present and keyboard is not None:
                    keyboard.toggle()

                status = "Left fist: hold to choose a window | Open hand: select"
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

                if keyboard is not None:
                    keyboard.update()
                if window_switcher is not None:
                    window_switcher.update()

                key = cv2.waitKey(1) & 0xFF
                if key == ord("k"):
                    if keyboard is not None:
                        try:
                            keyboard.toggle()
                        except Exception as error:
                            print(f"Ошибка переключения клавиатуры: {type(error).__name__}: {error}")
                    else:
                        print("Клавиатура не создана. Проверьте сообщение об ошибке при запуске.")
                elif key == ord("q"):
                    break
    finally:
        release_mouse_buttons(mouse_state)
        if keyboard is not None:
            keyboard.close()
        if window_switcher is not None:
            window_switcher.destroy()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGestureControl остановлен.")
        sys.exit(0)

