import ctypes
import json
import math
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

try:
    import tkinter as tk
except ImportError:
    tk = None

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
from gestures.v_sign import VSignGesture
from click_tuning import (
    MOUSE_PRESS_RATIO,
    MOUSE_RELEASE_RATIO,
    MOUSE_THRESHOLD_DIVISOR,
    KEYBOARD_PRESS_RATIO,
    KEYBOARD_RELEASE_RATIO,
)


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
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
INPUT_KEYBOARD = 1
VK_BACK = 0x08
VK_RETURN = 0x0D
VK_MENU = 0x12
VK_TAB = 0x09


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", KEYBDINPUT),
        ("mi", MOUSEINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", INPUT_UNION),
    ]


def send_keyboard_input(key: str = "", virtual_key: int | None = None) -> bool:
    """Send one Unicode character or a virtual key to the focused application."""
    user32 = ctypes.windll.user32
    events = (INPUT * 2)()

    if virtual_key is not None:
        down = KEYBDINPUT(virtual_key, 0, 0, 0, 0)
        up = KEYBDINPUT(virtual_key, 0, KEYEVENTF_KEYUP, 0, 0)
    else:
        if not key:
            return False
        down = KEYBDINPUT(0, ord(key), KEYEVENTF_UNICODE, 0, 0)
        up = KEYBDINPUT(0, ord(key), KEYEVENTF_UNICODE | KEYEVENTF_KEYUP, 0, 0)

    events[0].type = INPUT_KEYBOARD
    events[0].union.ki = down
    events[1].type = INPUT_KEYBOARD
    events[1].union.ki = up

    user32.SendInput.argtypes = [
        ctypes.c_uint,
        ctypes.POINTER(INPUT),
        ctypes.c_int,
    ]
    user32.SendInput.restype = ctypes.c_uint
    return user32.SendInput(2, events, ctypes.sizeof(INPUT)) == 2


def send_alt_tab() -> bool:
    """Send one complete Alt+Tab shortcut to Windows."""
    user32 = ctypes.windll.user32
    events = (INPUT * 4)()
    sequence = (
        (VK_MENU, 0),
        (VK_TAB, 0),
        (VK_TAB, KEYEVENTF_KEYUP),
        (VK_MENU, KEYEVENTF_KEYUP),
    )
    for index, (virtual_key, flags) in enumerate(sequence):
        events[index].type = INPUT_KEYBOARD
        events[index].union.ki = KEYBDINPUT(virtual_key, 0, flags, 0, 0)

    user32.SendInput.argtypes = [
        ctypes.c_uint,
        ctypes.POINTER(INPUT),
        ctypes.c_int,
    ]
    user32.SendInput.restype = ctypes.c_uint
    return user32.SendInput(4, events, ctypes.sizeof(INPUT)) == 4


class VirtualKeyboard:
    """Translucent, non-activating keyboard controlled by hand landmarks."""

    WINDOW_COLOR = "#182536"
    WINDOW_WIDTH = 1400
    WINDOW_HEIGHT = 470
    KEY_HEIGHT = 70
    KEY_WIDTH = 96
    KEY_GAP = 10

    def __init__(self, screen_width: int, screen_height: int):
        if tk is None:
            raise RuntimeError("В этой установке Python отсутствует tkinter.")

        self.screen_width = screen_width
        self.screen_height = screen_height

        # The keyboard overlay now covers the entire desktop.
        self.width = screen_width
        self.height = screen_height
        self.x = 0
        self.y = 0

        # Scale the layout to the current display resolution.
        self.KEY_GAP = max(6, round(self.width * 0.008))
        self.KEY_HEIGHT = max(64, round(self.height * 0.135))
        horizontal_margin = round(self.width * 0.025)
        self.KEY_WIDTH = max(
            42,
            (self.width - 2 * horizontal_margin - 11 * self.KEY_GAP) // 12,
        )
        self.key_width = self.KEY_WIDTH
        self.key_font_size = max(19, round(self.height * 0.032))
        self.title_font_size = max(11, round(self.height * 0.017))
        self.visible = False
        self.language = "EN"
        self.shift = False
        self.hovered_key = None
        self.left_hovered_key = None
        self.flash_tokens = {}
        self.flash_counter = 0
        self.pointer_items = {}
        self.pointer_positions = {}
        self.keys = []
        self.key_items = {}

        self.root = tk.Tk()
        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.configure(bg=self.WINDOW_COLOR)
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.62)

        self.canvas = tk.Canvas(
            self.root,
            width=self.width,
            height=self.height,
            bg=self.WINDOW_COLOR,
            highlightthickness=0,
            bd=0,
        )
        self.canvas.pack()
        self.root.geometry(
            f"{self.width}x{self.height}+{self.x}+{self.y}"
        )
        self.root.update_idletasks()
        self._set_native_window_styles()
        self._draw()

    def _set_native_window_styles(self) -> None:
        """Keep the overlay above other windows without activating or blocking them."""
        user32 = ctypes.windll.user32
        hwnd = self.root.winfo_id()

        GWL_EXSTYLE = -20
        WS_EX_TOOLWINDOW = 0x00000080
        WS_EX_NOACTIVATE = 0x08000000
        SWP_NOACTIVATE = 0x0010
        HWND_TOPMOST = ctypes.c_void_p(-1)

        get_style = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_style = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_style.restype = ctypes.c_ssize_t
        get_style.argtypes = [ctypes.c_void_p, ctypes.c_int]
        set_style.restype = ctypes.c_ssize_t
        set_style.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]

        style = get_style(hwnd, GWL_EXSTYLE)
        style |= WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
        set_style(hwnd, GWL_EXSTYLE, style)

        user32.SetWindowPos.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
        ]
        user32.SetWindowPos.restype = ctypes.c_int
        user32.SetWindowPos(
            ctypes.c_void_p(hwnd),
            HWND_TOPMOST,
            self.x,
            self.y,
            self.width,
            self.height,
            SWP_NOACTIVATE,
        )

    def _add_key(self, label: str, action: str, x: int, y: int, width: int):
        key = {
            "label": label,
            "action": action,
            "x1": x,
            "y1": y,
            "x2": x + width,
            "y2": y + self.KEY_HEIGHT,
        }
        self.keys.append(key)
        return x + width + self.KEY_GAP

    def _center_start(self, total_width: int) -> int:
        return (self.width - total_width) // 2

    def _build_keys(self) -> None:
        self.keys = []
        kw = self.key_width
        gap = self.KEY_GAP
        row_y = (
            round(self.height * 0.17),
            round(self.height * 0.36),
            round(self.height * 0.55),
        )

        # Full alphabet rows. Russian includes all 33 letters, including ё.
        rows = {
            "EN": ("qwertyuiop", "asdfghjkl", "zxcvbnm"),
            "RU": ("ёйцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"),
        }
        active_rows = rows[self.language]

        for row_index, chars in enumerate(active_rows):
            y = row_y[row_index]
            if row_index == 2:
                shift_width = round(kw * 1.1)
                backspace_width = round(kw * 1.1)
                row_width = (
                    shift_width + len(chars) * kw + backspace_width
                    + (len(chars) + 1) * gap
                )
                x = self._center_start(row_width)
                x = self._add_key("SHIFT", ("shift",), x, y, shift_width)
            else:
                row_width = len(chars) * kw + (len(chars) - 1) * gap
                x = self._center_start(row_width)

            for char in chars:
                label = char.upper() if self.shift else char
                x = self._add_key(label, ("char", char), x, y, kw)

            if row_index == 2:
                self._add_key("⌫", ("backspace",), x, y, backspace_width)

        bottom = [
            ("RU" if self.language == "RU" else "EN", ("language",), round(kw * 1.0)),
            (",", ("char", ","), round(kw * 0.65)),
            (".", ("char", "."), round(kw * 0.65)),
            ("SPACE", ("char", " "), round(kw * 4.0)),
            ("ENTER", ("enter",), round(kw * 1.3)),
        ]
        bottom_width = sum(item[2] for item in bottom) + gap * (len(bottom) - 1)
        x = self._center_start(bottom_width)
        bottom_y = round(self.height * 0.77)
        for label, action, width in bottom:
            x = self._add_key(label, action, x, bottom_y, width)

    def _draw(self) -> None:
        self.canvas.delete("all")
        # Canvas item IDs become invalid after delete("all"), so recreate
        # active pointers from their last known positions after every redraw.
        self.pointer_items = {}
        self.key_items = {}
        self.canvas.create_rectangle(
            5, 5, self.width - 5, self.height - 5,
            fill="#131d2b", outline="#718096", width=2,
        )
        title = "GESTURECONTROL  ·  TOUCH TO TYPE"
        self.canvas.create_text(
            18, 22, text=title, anchor="w",
            fill="#cbd5e1", font=("Segoe UI", self.title_font_size, "bold"),
        )
        self._build_keys()

        for index, key in enumerate(self.keys):
            right_hovered = index == self.hovered_key
            left_hovered = index == self.left_hovered_key
            fill = "#35d05b" if index in self.flash_tokens else ("#e2e8f0" if right_hovered else "#29384a")
            outline = "#ffffff" if left_hovered else "#536477"
            rect = self.canvas.create_rectangle(
                key["x1"], key["y1"], key["x2"], key["y2"],
                fill=fill, stipple="gray50" if right_hovered else "",
                outline=outline, width=3 if left_hovered else 1,
            )
            text = self.canvas.create_text(
                (key["x1"] + key["x2"]) // 2,
                (key["y1"] + key["y2"]) // 2,
                text=key["label"], fill="#f3f6fa",
                font=("Segoe UI", self.key_font_size, "bold"),
            )
            self.key_items[index] = (rect, text)

        # Only the left-hand virtual pointer is drawn on the keyboard.
        # The right hand controls the native Windows cursor; hide its blue dot.
        if "left" in self.pointer_positions:
            px, py = self.pointer_positions["left"]
            self.pointer_items["left"] = self.canvas.create_oval(
                px - 8, py - 8, px + 8, py + 8,
                fill="#ffcf5a", outline="white", width=2,
            )

    def _key_index_at(self, screen_x: int, screen_y: int):
        if not self.visible:
            return None
        local_x = screen_x - self.x
        local_y = screen_y - self.y
        for index, key in enumerate(self.keys):
            if (
                key["x1"] <= local_x <= key["x2"]
                and key["y1"] <= local_y <= key["y2"]
            ):
                return index
        return None

    def update_pointer(self, screen_x: int, screen_y: int, pointer_id: str = "right") -> None:
        if not self.visible:
            return
        px, py = screen_x - self.x, screen_y - self.y
        self.pointer_positions[pointer_id] = (px, py)

        # The right hand uses the real Windows cursor. Only the left hand
        # needs a separately rendered pointer on the virtual keyboard.
        if pointer_id == "left":
            if pointer_id not in self.pointer_items:
                self.pointer_items[pointer_id] = self.canvas.create_oval(
                    px - 8, py - 8, px + 8, py + 8,
                    fill="#ffcf5a", outline="white", width=2,
                )
            else:
                self.canvas.coords(
                    self.pointer_items[pointer_id],
                    px - 8, py - 8, px + 8, py + 8,
                )

        next_hovered = self._key_index_at(screen_x, screen_y)
        if pointer_id == "right":
            self.hovered_key = next_hovered
        elif pointer_id == "left":
            self.left_hovered_key = next_hovered

        # Right thumb: translucent white fill. Left thumb: white outline.
        # Both effects are independent and can be visible on different keys
        # (or together on the same key).
        for index, (rect, _) in self.key_items.items():
            right_hovered = index == self.hovered_key
            left_hovered = index == self.left_hovered_key
            self.canvas.itemconfigure(
                rect,
                fill="#35d05b" if index in self.flash_tokens else ("#e2e8f0" if right_hovered else "#29384a"),
                stipple="gray50" if right_hovered and index not in self.flash_tokens else "",
                outline="#ffffff" if left_hovered else "#536477",
                width=3 if left_hovered else 1,
            )

    def _flash_key(self, index: int) -> None:
        """Briefly flash an activated key green."""
        self.flash_counter += 1
        token = self.flash_counter
        self.flash_tokens[index] = token
        if index in self.key_items:
            rect, _ = self.key_items[index]
            self.canvas.itemconfigure(rect, fill="#35d05b", stipple="")

        def clear_flash():
            if self.flash_tokens.get(index) != token:
                return
            self.flash_tokens.pop(index, None)
            if index in self.key_items:
                rect, _ = self.key_items[index]
                right_hovered = index == self.hovered_key
                left_hovered = index == self.left_hovered_key
                self.canvas.itemconfigure(
                    rect,
                    fill="#e2e8f0" if right_hovered else "#29384a",
                    stipple="gray50" if right_hovered else "",
                    outline="#ffffff" if left_hovered else "#536477",
                    width=3 if left_hovered else 1,
                )

        self.root.after(180, clear_flash)

    def activate_at(self, screen_x: int, screen_y: int, pointer_id: str = "right") -> bool:
        index = self._key_index_at(screen_x, screen_y)
        if index is None:
            return False

        action = self.keys[index]["action"]
        kind = action[0]
        self._flash_key(index)

        if kind == "char":
            character = action[1].upper() if self.shift else action[1]
            success = send_keyboard_input(key=character)
            if self.shift:
                self.shift = False
                self._draw()
            return success
        if kind == "backspace":
            return send_keyboard_input(virtual_key=VK_BACK)
        if kind == "enter":
            return send_keyboard_input(virtual_key=VK_RETURN)
        if kind == "shift":
            self.shift = not self.shift
            self._draw()
            return True
        if kind == "language":
            self.language = "RU" if self.language == "EN" else "EN"
            self._draw()
            return True
        return False

    def toggle(self) -> None:
        if self.visible:
            self.root.withdraw()
            self.visible = False
            self.hovered_key = None
            print("Виртуальная клавиатура скрыта.")
            return

        self._draw()
        self.root.deiconify()
        self.root.update_idletasks()
        self._set_native_window_styles()
        user32 = ctypes.windll.user32
        user32.ShowWindow.argtypes = [ctypes.c_void_p, ctypes.c_int]
        user32.ShowWindow.restype = ctypes.c_int
        shown = user32.ShowWindow(
            ctypes.c_void_p(self.root.winfo_id()), 4
        )  # SW_SHOWNOACTIVATE
        self.root.update_idletasks()
        self.visible = True
        print(
            f"Виртуальная клавиатура показана "
            f"(HWND={self.root.winfo_id()}, ShowWindow={shown})."
        )

    def update(self) -> None:
        try:
            self.root.update()
        except tk.TclError:
            self.visible = False

    def close(self) -> None:
        try:
            self.root.destroy()
        except tk.TclError:
            pass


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
    v_sign_gesture = VSignGesture()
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
    left_keyboard_state = {"left": False, "right": False, "key_pinch": False}
    cursor_state = {"x": None, "y": None}
    left_cursor_state = {"x": None, "y": None}
    try:
        keyboard = VirtualKeyboard(screen_width, screen_height)
        print("Виртуальная клавиатура инициализирована. Нажмите K в окне камеры для проверки.")
    except Exception as error:
        keyboard = None
        print(f"Не удалось создать виртуальную клавиатуру: {type(error).__name__}: {error}")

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

                fist_detected = False
                snap_detected = False
                alt_tab_detected = False
                hand_position = None
                left_hand_present = False
                right_hand_present = False

                if results.multi_hand_landmarks:
                    for hand_index, hand_landmarks in enumerate(results.multi_hand_landmarks):
                        handedness = results.multi_handedness[hand_index].classification[0].label
                        if handedness == "Left":
                            left_hand_present = True
                            if keyboard is not None and keyboard.visible:
                                update_mouse_controls(hand_landmarks, screen_width, screen_height, left_keyboard_state, left_cursor_state, keyboard, keyboard_only=True, pointer_id="left")
                            else:
                                fist_detected = gesture.detect(hand_landmarks)
                                hand_position = gesture.get_position(hand_landmarks)
                        elif handedness == "Right":
                            # All other gestures (cursor, clicks, keyboard, finger snap)
                            # are handled only by the right hand.
                            right_hand_present = True
                            update_mouse_controls(
                                hand_landmarks,
                                screen_width,
                                screen_height,
                                mouse_state,
                                cursor_state,
                                keyboard,
                                # Keep the native Windows cursor tracking the right thumb,
                                # including while the virtual keyboard is open.
                                keyboard_only=False,
                                pointer_id="right",
                            )
                            snap_detected = snap_gesture.detect(hand_landmarks)
                            alt_tab_detected = v_sign_gesture.detect(hand_landmarks)

                        if display_config["show_landmarks"]:
                            mp_drawing.draw_landmarks(
                                frame,
                                hand_landmarks,
                                mp_hands.HAND_CONNECTIONS,
                            )

                if not right_hand_present:
                    v_sign_gesture.reset()

                # A stable V sign on the right hand sends one Alt+Tab shortcut.
                if alt_tab_detected:
                    if send_alt_tab():
                        print("Alt+Tab: переключение окна.")
                    else:
                        print("Не удалось отправить Alt+Tab.")

                # A detected finger snap toggles the custom transparent keyboard.
                if snap_detected and right_hand_present and drag_window is None and keyboard is not None:
                    keyboard.toggle()

                if keyboard is not None and keyboard.visible:
                    fist_detected = False
                    if drag_window is not None:
                        drag_window = None
                        start_hand_position = None
                        start_window_position = None
                        smoothed_x = None
                        smoothed_y = None
                        target_title = ""
                        snap_candidate = None
                        missing_frames = 0
                        hand_lost_frames = 0

                if fist_detected:
                    fist_frames += 1
                    missing_frames = 0
                    hand_lost_frames = 0
                else:
                    fist_frames = 0
                    if drag_window is not None:
                        if left_hand_present:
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

                if keyboard is not None:
                    keyboard.update()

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
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nGestureControl остановлен.")
        sys.exit(0)
