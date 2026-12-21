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



# Windows mouse_event flags.
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010


def update_mouse_controls(hand_landmarks, screen_width: int, screen_height: int,
                          mouse_state: dict, cursor_state: dict) -> None:
    """Move the cursor with the thumb and hold mouse buttons while pinching."""
    points = hand_landmarks.landmark

    # Thumb tip (4), index tip (8), pinky tip (20), wrist (0), middle MCP (9).
    thumb = points[4]
    index_tip = points[8]
    pinky_tip = points[20]
    wrist = points[0]
    middle_mcp = points[9]

    hand_scale = ((wrist.x - middle_mcp.x) ** 2 +
                  (wrist.y - middle_mcp.y) ** 2) ** 0.5
    if hand_scale <= 1e-6:
        return

    # Increase cursor travel: a smaller hand movement produces a larger
    # cursor movement. Keep the center of the camera view at screen center.
    cursor_gain = 2.0
    target_x = (0.5 + (thumb.x - 0.5) * cursor_gain) * screen_width
    target_y = (0.5 + (thumb.y - 0.5) * cursor_gain) * screen_height
    target_x = max(0, min(screen_width - 1, target_x))
    target_y = max(0, min(screen_height - 1, target_y))

    # Low-pass filtering smooths small frame-to-frame landmark fluctuations.
    cursor_smoothing = 0.25
    if cursor_state.get("x") is None or cursor_state.get("y") is None:
        cursor_state["x"] = target_x
        cursor_state["y"] = target_y
    else:
        cursor_state["x"] += cursor_smoothing * (target_x - cursor_state["x"])
        cursor_state["y"] += cursor_smoothing * (target_y - cursor_state["y"])

    cursor_x = round(cursor_state["x"])
    cursor_y = round(cursor_state["y"])
    ctypes.windll.user32.SetCursorPos(cursor_x, cursor_y)

    index_distance = ((thumb.x - index_tip.x) ** 2 +
                      (thumb.y - index_tip.y) ** 2) ** 0.5
    pinky_distance = ((thumb.x - pinky_tip.x) ** 2 +
                      (thumb.y - pinky_tip.y) ** 2) ** 0.5

    # Separate press/release thresholds provide hysteresis and reduce flicker.
    # A button stays held until the fingers clearly separate again.
    controls = (
        ("left", index_distance, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
        ("right", pinky_distance, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
    )
    for name, distance, down_flag, up_flag in controls:
        is_pressed = mouse_state[name]
        should_press = distance <= (0.28 / 3) * hand_scale
        should_release = distance >= (0.40 / 3) * hand_scale

        if not is_pressed and should_press:
            ctypes.windll.user32.mouse_event(down_flag, 0, 0, 0, 0)
            mouse_state[name] = True
        elif is_pressed and should_release:
            ctypes.windll.user32.mouse_event(up_flag, 0, 0, 0, 0)
            mouse_state[name] = False


def release_mouse_buttons(mouse_state: dict) -> None:
    """Release any mouse buttons still held, e.g. when the hand disappears."""
    user32 = ctypes.windll.user32
    if mouse_state.get("left"):
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        mouse_state["left"] = False
    if mouse_state.get("right"):
        user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        mouse_state["right"] = False


def _get_process_ids(image_name: str) -> list[int]:
    """Return PIDs of running processes with the given executable name."""
    from ctypes import wintypes

    TH32CS_SNAPPROCESS = 0x00000002
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    class PROCESSENTRY32W(ctypes.Structure):
        _fields_ = [
            ("dwSize", wintypes.DWORD),
            ("cntUsage", wintypes.DWORD),
            ("th32ProcessID", wintypes.DWORD),
            ("th32DefaultHeapID", ctypes.c_size_t),
            ("th32ModuleID", wintypes.DWORD),
            ("cntThreads", wintypes.DWORD),
            ("th32ParentProcessID", wintypes.DWORD),
            ("pcPriClassBase", ctypes.c_long),
            ("dwFlags", wintypes.DWORD),
            ("szExeFile", wintypes.WCHAR * 260),
        ]

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    snapshot = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snapshot == INVALID_HANDLE_VALUE:
        return []

    entry = PROCESSENTRY32W()
    entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
    process_ids = []

    try:
        if kernel32.Process32FirstW(snapshot, ctypes.byref(entry)):
            while True:
                if entry.szExeFile.lower() == image_name.lower():
                    process_ids.append(int(entry.th32ProcessID))
                if not kernel32.Process32NextW(snapshot, ctypes.byref(entry)):
                    break
    finally:
        kernel32.CloseHandle(snapshot)

    return process_ids


def _terminate_process(pid: int) -> bool:
    """Terminate a process by PID using the Windows API."""
    from ctypes import wintypes

    PROCESS_TERMINATE = 0x0001
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]

    process_handle = kernel32.OpenProcess(PROCESS_TERMINATE, False, pid)
    if not process_handle:
        return False

    try:
        return bool(kernel32.TerminateProcess(process_handle, 1))
    finally:
        kernel32.CloseHandle(process_handle)


def toggle_windows_keyboard() -> tuple[bool, str]:
    """Stop a running Windows keyboard process by PID, or launch OSK."""
    for image_name, label in (
        ("osk.exe", "Экранная клавиатура"),
        ("TabTip.exe", "Сенсорная клавиатура Windows"),
    ):
        process_ids = _get_process_ids(image_name)
        if process_ids:
            terminated = [_terminate_process(pid) for pid in process_ids]
            stopped_ids = [
                str(pid) for pid, ok in zip(process_ids, terminated) if ok
            ]
            if stopped_ids:
                return True, f"{label} закрыта (PID: {', '.join(stopped_ids)})."
            return False, (
                f"Найдены процессы {image_name} (PID: "
                f"{', '.join(map(str, process_ids))}), "
                "но Windows не разрешила их завершить."
            )

    shell32 = ctypes.windll.shell32
    osk_path = Path("C:/Windows/System32/osk.exe")
    result = shell32.ShellExecuteW(None, "open", str(osk_path), None, None, 1)

    if result <= 32:
        tabtip_path = Path(
            "C:/Program Files/Common Files/microsoft shared/ink/TabTip.exe"
        )
        if tabtip_path.exists():
            result = shell32.ShellExecuteW(
                None, "open", str(tabtip_path), None, None, 1
            )
        if result <= 32:
            return False, f"Windows не смогла запустить клавиатуру (ShellExecute: {result})."

    return True, "Команда запуска экранной клавиатуры отправлена."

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
    mouse_state = {"left": False, "right": False}
    cursor_state = {"x": None, "y": None}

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
                    update_mouse_controls(
                        results.multi_hand_landmarks[0],
                        screen_width,
                        screen_height,
                        mouse_state,
                        cursor_state,
                    )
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
        release_mouse_buttons(mouse_state)
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGestureControl остановлен.")
        sys.exit(0)
