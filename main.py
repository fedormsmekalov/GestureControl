import ctypes
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp

from actions.window_control import (
    get_foreground_window,
    get_snap_rect,
    get_snap_zone,
    get_release_action,
    apply_release_action,
    move_window,
    prepare_window_for_drag,
    snap_window,
)
from gestures.fist import FistGesture
from gestures.snap import FingerSnapGesture


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "config.json"

SNAP_LABELS = {
    "left": "LEFT HALF",
    "right": "RIGHT HALF",
    "top_left": "TOP-LEFT QUARTER",
    "top_right": "TOP-RIGHT QUARTER",
    "bottom_left": "BOTTOM-LEFT QUARTER",
    "bottom_right": "BOTTOM-RIGHT QUARTER",
}


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _find_keyboard_window():
    """Return the handle of an already open Windows keyboard."""
    user32 = ctypes.windll.user32
    for window_class in ("OSKMainClass", "IPTip_Main_Window"):
        hwnd = user32.FindWindowW(window_class, None)
        if hwnd:
            return hwnd
    return None


def _activate_keyboard_window(hwnd) -> bool:
    """Bring the keyboard to the foreground and give it keyboard focus."""
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    SW_RESTORE = 9
    HWND_TOP = 0
    SWP_NOSIZE = 0x0001
    SWP_NOMOVE = 0x0002
    SWP_SHOWWINDOW = 0x0040

    user32.ShowWindow(hwnd, SW_RESTORE)
    user32.SetWindowPos(
        hwnd, HWND_TOP, 0, 0, 0, 0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
    )

    foreground = user32.GetForegroundWindow()
    current_thread = kernel32.GetCurrentThreadId()
    foreground_thread = user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
    keyboard_thread = user32.GetWindowThreadProcessId(hwnd, None)

    attached_foreground = False
    attached_keyboard = False
    try:
        if foreground_thread and foreground_thread != current_thread:
            attached_foreground = bool(
                user32.AttachThreadInput(current_thread, foreground_thread, True)
            )
        if keyboard_thread and keyboard_thread != current_thread:
            attached_keyboard = bool(
                user32.AttachThreadInput(current_thread, keyboard_thread, True)
            )

        user32.BringWindowToTop(hwnd)
        activated = bool(user32.SetForegroundWindow(hwnd))
        user32.SetActiveWindow(hwnd)
        user32.SetFocus(hwnd)
        return activated or user32.GetForegroundWindow() == hwnd
    finally:
        if attached_keyboard:
            user32.AttachThreadInput(current_thread, keyboard_thread, False)
        if attached_foreground:
            user32.AttachThreadInput(current_thread, foreground_thread, False)


def toggle_windows_keyboard() -> tuple[bool, str]:
    """Toggle the Windows keyboard and activate it immediately after launch."""
    user32 = ctypes.windll.user32
    hwnd = _find_keyboard_window()

    if hwnd:
        if user32.PostMessageW(hwnd, 0x0010, 0, 0):  # WM_CLOSE
            return True, "Экранная клавиатура закрывается."
        return False, "Не удалось закрыть экранную клавиатуру."

    shell32 = ctypes.windll.shell32
    osk_path = Path("C:/Windows/System32/osk.exe")
    result = shell32.ShellExecuteW(None, "open", str(osk_path), None, None, 1)

    if result <= 32:
        # On some Windows installations osk.exe requires elevation.
        # TabTip is the built-in touch keyboard fallback.
        tabtip_path = Path("C:/Program Files/Common Files/microsoft shared/ink/TabTip.exe")
        if tabtip_path.exists():
            result = shell32.ShellExecuteW(
                None, "open", str(tabtip_path), None, None, 1
            )
        if result <= 32:
            return False, f"Windows не смогла запустить клавиатуру (ShellExecute: {result})."

    # The keyboard window may appear a little after ShellExecute returns.
    import time
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        hwnd = _find_keyboard_window()
        if hwnd:
            if _activate_keyboard_window(hwnd):
                return True, "Клавиатура запущена и активирована."
            return True, "Клавиатура запущена, но Windows не разрешила передать ей фокус."
        time.sleep(0.05)

    return True, "Команда запуска отправлена; окно клавиатуры пока не найдено."

def draw_snap_preview(frame, zone: str) -> None:
    """Show the selected screen area as an overlay in the camera preview."""
    if zone is None:
        return

    target = get_snap_rect(zone)
    if target is None:
        return

    x, y, width, height = target
    frame_height, frame_width = frame.shape[:2]
    screen_width = ctypes.windll.user32.GetSystemMetrics(0)
    screen_height = ctypes.windll.user32.GetSystemMetrics(1)

    x1 = max(0, min(frame_width - 1, round(x / screen_width * frame_width)))
    y1 = max(0, min(frame_height - 1, round(y / screen_height * frame_height)))
    x2 = max(0, min(frame_width - 1, round((x + width) / screen_width * frame_width)))
    y2 = max(0, min(frame_height - 1, round((y + height) / screen_height * frame_height)))

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 210, 255), -1)
    cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 255), 3)

    label = SNAP_LABELS.get(zone, zone.upper())
    cv2.putText(
        frame, label, (max(12, x1 + 12), max(28, y1 + 32)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 210, 255), 2,
    )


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
    snap_config = config.get("snap", {})

    if not fist_config.get("enabled", False):
        print("Жест fist отключён в config.json.")
        return

    gesture = FistGesture(curl_ratio=fist_config["curl_ratio"])
    snap_gesture = FingerSnapGesture()
    stable_frames_required = max(1, detection_config["stable_frames"])
    missing_frames_to_reset = max(1, detection_config["missing_frames_to_reset"])
    sensitivity = fist_config["sensitivity"]
    snap_enabled = snap_config.get("enabled", True)
    snap_edge_margin = max(1, snap_config.get("edge_margin", 55))
    smoothing = min(1.0, max(0.05, float(fist_config.get("smoothing", 0.25))))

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
    hand_lost_frames = 0
    drag_window = None
    start_hand_position = None
    start_window_position = None
    target_title = ""
    snap_candidate = None
    smoothed_x = None
    smoothed_y = None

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
                snap_detected = False
                hand_position = None
                hand_present = bool(results.multi_hand_landmarks)

                if results.multi_hand_landmarks:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    fist_detected = gesture.detect(hand_landmarks)
                    snap_detected = snap_gesture.detect(hand_landmarks)
                    hand_position = gesture.get_position(hand_landmarks)

                    if display_config["show_landmarks"]:
                        mp_drawing.draw_landmarks(
                            frame,
                            hand_landmarks,
                            mp_hands.HAND_CONNECTIONS,
                        )

                # A detected finger snap opens the built-in Windows On-Screen Keyboard.
                # Do not launch it in the middle of an active window drag.
                if snap_detected and drag_window is None:
                    toggled, message = toggle_windows_keyboard()
                    print(message)

                if fist_detected:
                    fist_frames += 1
                    missing_frames = 0
                    hand_lost_frames = 0
                else:
                    fist_frames = 0
                    if drag_window is not None:
                        if hand_present:
                            # An open hand means an intentional release.
                            missing_frames += 1
                            hand_lost_frames = 0
                        else:
                            # Losing the hand is not a snap gesture. Stop safely
                            # without snapping the window to the bottom edge.
                            hand_lost_frames += 1
                            missing_frames = 0

                # Capture the active application after a stable fist is detected.
                if (
                    fist_frames >= stable_frames_required
                    and drag_window is None
                    and hand_position is not None
                ):
                    target = get_foreground_window()
                    if target is not None:
                        candidate_hwnd, _, candidate_title = target
                        resized_rect = prepare_window_for_drag(candidate_hwnd)
                        if resized_rect is not None:
                            drag_window = candidate_hwnd
                            target_title = candidate_title
                            start_hand_position = hand_position
                            # Start movement from the resized window position.
                            # Its dimensions remain quarter-screen for the whole drag.
                            start_window_position = (resized_rect.left, resized_rect.top)
                            snap_candidate = None
                            smoothed_x = float(resized_rect.left)
                            smoothed_y = float(resized_rect.top)
                            print(f"Перетаскивание окна (размер 1/4 экрана): {target_title}")
                        else:
                            print("Не удалось подготовить окно к перетаскиванию.")
                    else:
                        print("Не удалось выбрать активное окно. Сначала активируйте нужное окно.")

                # Move the window while the fist is held, and continuously update
                # the snap candidate from the window's actual position.
                if drag_window is not None and fist_detected and hand_position is not None:
                    dx = (hand_position[0] - start_hand_position[0]) * screen_width * sensitivity
                    dy = (hand_position[1] - start_hand_position[1]) * screen_height * sensitivity
                    target_x = start_window_position[0] + dx
                    target_y = start_window_position[1] + dy

                    # Exponential smoothing filters small frame-to-frame hand jitter.
                    if smoothed_x is None or smoothed_y is None:
                        smoothed_x = float(target_x)
                        smoothed_y = float(target_y)
                    else:
                        smoothed_x += smoothing * (target_x - smoothed_x)
                        smoothed_y += smoothing * (target_y - smoothed_y)

                    new_x = round(smoothed_x)
                    new_y = round(smoothed_y)

                    if not move_window(drag_window, new_x, new_y):
                        drag_window = None
                        target_title = ""
                        snap_candidate = None
                    elif snap_enabled:
                        snap_candidate = get_snap_zone(drag_window, snap_edge_margin)
                    else:
                        snap_candidate = None

                # A visible open hand releases and optionally snaps the window.
                if drag_window is not None and missing_frames >= missing_frames_to_reset:
                    if snap_candidate is not None and snap_enabled:
                        if snap_window(drag_window, snap_candidate):
                            print(f"Окно закреплено: {SNAP_LABELS[snap_candidate]}")
                        else:
                            print("Не удалось закрепить окно.")
                    else:
                        release_action = get_release_action(drag_window, snap_edge_margin)
                        if release_action and apply_release_action(drag_window, release_action):
                            action_label = "развёрнуто на весь экран" if release_action == "maximize" else "свёрнуто"
                            print(f"Окно {action_label}: {target_title}")
                        else:
                            print(f"Перетаскивание завершено: {target_title}")

                    drag_window = None
                    start_hand_position = None
                    start_window_position = None
                    smoothed_x = None
                    smoothed_y = None
                    target_title = ""
                    snap_candidate = None
                    missing_frames = 0
                    hand_lost_frames = 0

                # If the hand disappears from the camera, finish without snapping.
                if drag_window is not None and hand_lost_frames >= missing_frames_to_reset:
                    print(f"Рука потеряна — окно оставлено на месте: {target_title}")
                    drag_window = None
                    start_hand_position = None
                    start_window_position = None
                    target_title = ""
                    snap_candidate = None
                    missing_frames = 0
                    hand_lost_frames = 0

                if drag_window is not None:
                    if snap_candidate:
                        status = f"RELEASE TO SNAP: {SNAP_LABELS[snap_candidate]}"
                        status_color = (0, 210, 255)
                    else:
                        status = f"DRAGGING: {target_title[:32]}"
                        status_color = (0, 255, 0)
                elif fist_detected:
                    status = "FIST: preparing..."
                    status_color = (0, 200, 255)
                else:
                    status = "Make a fist to grab active window"
                    status_color = (255, 255, 255)

                if drag_window is not None and snap_candidate and snap_config.get("preview", True):
                    draw_snap_preview(frame, snap_candidate)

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
