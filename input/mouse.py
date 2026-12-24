"""Mouse pointer, pinch-click and button-release controls."""
import ctypes
import math
import time

from click_tuning import (
    MOUSE_PRESS_RATIO, MOUSE_RELEASE_RATIO, MOUSE_THRESHOLD_DIVISOR,
    KEYBOARD_PRESS_RATIO, KEYBOARD_RELEASE_RATIO,
)
from input.keyboard import (
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
    MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP,
)

def update_mouse_controls(hand_landmarks, screen_width: int, screen_height: int,
                          mouse_state: dict, cursor_state: dict,
                          keyboard: "VirtualKeyboard | None" = None, keyboard_only: bool = False, pointer_id: str = "right") -> None:
    """Move the cursor and process pinches as mouse or virtual-keyboard input."""
    points = hand_landmarks.landmark
    thumb = points[4]
    index_tip = points[8]
    pinky_tip = points[20]
    wrist = points[0]
    middle_mcp = points[9]

    hand_scale = ((wrist.x - middle_mcp.x) ** 2 +
                  (wrist.y - middle_mcp.y) ** 2) ** 0.5
    if hand_scale <= 1e-6:
        return

    # A smaller movement of the thumb produces a larger cursor movement.
    cursor_gain = 2.0
    target_x = (0.5 + (thumb.x - 0.5) * cursor_gain) * screen_width
    target_y = (0.5 + (thumb.y - 0.5) * cursor_gain) * screen_height
    target_x = max(0, min(screen_width - 1, target_x))
    target_y = max(0, min(screen_height - 1, target_y))

    # Stationary lock prevents landmark jitter from moving the cursor.
    # The longer the hand stays still, the farther it must move to unlock.
    # Once movement starts, the One Euro Filter keeps the cursor smooth.
    now = time.perf_counter()
    if cursor_state.get("x") is None or cursor_state.get("y") is None:
        cursor_state["x"] = target_x
        cursor_state["y"] = target_y
        cursor_state["raw_x"] = target_x
        cursor_state["raw_y"] = target_y
        cursor_state["dx"] = 0.0
        cursor_state["dy"] = 0.0
        cursor_state["timestamp"] = now
        cursor_state["stationary"] = True
        cursor_state["rest_x"] = target_x
        cursor_state["rest_y"] = target_y
        cursor_state["stationary_since"] = now
        cursor_state["slow_since"] = None
    else:
        dt = max(0.001, min(0.1, now - cursor_state.get("timestamp", now)))

        if cursor_state.get("stationary", True):
            rest_dx = target_x - cursor_state["rest_x"]
            rest_dy = target_y - cursor_state["rest_y"]
            stationary_since = cursor_state.get("stationary_since", now)
            stationary_duration = max(0.0, now - stationary_since)
            movement_threshold = 20.0 + min(100.0, stationary_duration * 25.0)
            if math.hypot(rest_dx, rest_dy) >= movement_threshold:
                cursor_state["stationary"] = False
                cursor_state["slow_since"] = None
                cursor_state["raw_x"] = target_x
                cursor_state["raw_y"] = target_y
                cursor_state["dx"] = 0.0
                cursor_state["dy"] = 0.0
                cursor_state["timestamp"] = now
        else:
            derivative_cutoff = 1.0
            min_cutoff = 0.8
            beta = 0.025

            def filter_alpha(cutoff: float) -> float:
                tau = 1.0 / (2.0 * math.pi * cutoff)
                return 1.0 / (1.0 + tau / dt)

            raw_dx = (target_x - cursor_state["raw_x"]) / dt
            raw_dy = (target_y - cursor_state["raw_y"]) / dt
            derivative_alpha = filter_alpha(derivative_cutoff)
            cursor_state["dx"] += derivative_alpha * (raw_dx - cursor_state["dx"])
            cursor_state["dy"] += derivative_alpha * (raw_dy - cursor_state["dy"])

            cutoff_x = min_cutoff + beta * abs(cursor_state["dx"])
            cutoff_y = min_cutoff + beta * abs(cursor_state["dy"])
            alpha_x = filter_alpha(cutoff_x)
            alpha_y = filter_alpha(cutoff_y)
            cursor_state["x"] += alpha_x * (target_x - cursor_state["x"])
            cursor_state["y"] += alpha_y * (target_y - cursor_state["y"])

            # Re-enter the stationary lock after the hand settles. This
            # freezes the last cursor position instead of following residual
            # camera/landmark noise indefinitely.
            speed = math.hypot(cursor_state["dx"], cursor_state["dy"])
            if speed < 30.0:
                if cursor_state.get("slow_since") is None:
                    cursor_state["slow_since"] = now
                elif now - cursor_state["slow_since"] >= 0.30:
                    cursor_state["stationary"] = True
                    cursor_state["rest_x"] = target_x
                    cursor_state["rest_y"] = target_y
                    cursor_state["stationary_since"] = now
                    cursor_state["x"] = float(cursor_state.get("sent_x", cursor_state["x"]))
                    cursor_state["y"] = float(cursor_state.get("sent_y", cursor_state["y"]))
                    cursor_state["dx"] = 0.0
                    cursor_state["dy"] = 0.0
            else:
                cursor_state["slow_since"] = None

            cursor_state["raw_x"] = target_x
            cursor_state["raw_y"] = target_y
            cursor_state["timestamp"] = now

    # In stationary mode the filtered position is deliberately held fixed.
    filtered_x = round(cursor_state["x"])
    filtered_y = round(cursor_state["y"])
    if (
        filtered_x != cursor_state.get("sent_x")
        or filtered_y != cursor_state.get("sent_y")
    ):
        cursor_state["sent_x"] = filtered_x
        cursor_state["sent_y"] = filtered_y
        if not keyboard_only:
            ctypes.windll.user32.SetCursorPos(filtered_x, filtered_y)

    cursor_x = cursor_state["sent_x"]
    cursor_y = cursor_state["sent_y"]

    index_distance = ((thumb.x - index_tip.x) ** 2 +
                      (thumb.y - index_tip.y) ** 2) ** 0.5
    pinky_distance = ((thumb.x - pinky_tip.x) ** 2 +
                      (thumb.y - pinky_tip.y) ** 2) ** 0.5

    # Values are centralized in click_tuning.py for easy sensitivity tuning.
    press_threshold = (MOUSE_PRESS_RATIO / MOUSE_THRESHOLD_DIVISOR) * hand_scale
    release_threshold = (MOUSE_RELEASE_RATIO / MOUSE_THRESHOLD_DIVISOR) * hand_scale
    keyboard_press_threshold = KEYBOARD_PRESS_RATIO * hand_scale
    keyboard_release_threshold = KEYBOARD_RELEASE_RATIO * hand_scale

    # A wider threshold makes typing possible without pressing the fingertips hard.
    if keyboard is not None and keyboard.visible:
        if (
            not mouse_state.get("key_pinch", False)
            and index_distance <= keyboard_press_threshold
        ):
            if not keyboard.activate_at(cursor_x, cursor_y, pointer_id):
                key_index = keyboard._key_index_at(cursor_x, cursor_y)
                if key_index is None:
                    print("Касание зарегистрировано, но курсор находится вне клавиш.")
            mouse_state["key_pinch"] = True
        elif (
            mouse_state.get("key_pinch", False)
            and index_distance >= keyboard_release_threshold
        ):
            mouse_state["key_pinch"] = False

        # Do not leave a physical left mouse button held when switching modes.
        if mouse_state.get("left", False):
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            mouse_state["left"] = False
        keyboard.update_pointer(cursor_x, cursor_y, pointer_id)
    else:
        mouse_state["key_pinch"] = False
        is_left_pressed = mouse_state["left"]
        if not is_left_pressed and index_distance <= press_threshold:
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
            mouse_state["left"] = True
        elif is_left_pressed and index_distance >= release_threshold:
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            mouse_state["left"] = False

    # Thumb-pinky pinch continues to control the right mouse button.
    is_right_pressed = mouse_state["right"]
    if not is_right_pressed and pinky_distance <= press_threshold:
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        mouse_state["right"] = True
    elif is_right_pressed and pinky_distance >= release_threshold:
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        mouse_state["right"] = False


def release_mouse_buttons(mouse_state: dict) -> None:
    """Release any mouse buttons still held, e.g. when the hand disappears."""
    user32 = ctypes.windll.user32
    if mouse_state.get("left"):
        user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        mouse_state["left"] = False
    if mouse_state.get("right"):
        user32.mouse_event(MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        mouse_state["right"] = False


# Windows SendInput keyboard event definitions.
