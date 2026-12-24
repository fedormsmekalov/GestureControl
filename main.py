import ctypes
import codecs
import struct
import winreg
import json
import math
import os
import subprocess
import shutil
import textwrap
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp

try:
    import tkinter as tk
except ImportError:
    tk = None

from gestures.snap import FingerSnapGesture
from gestures.fist import FistGesture
from actions.window_switcher import WindowSwitcher
from click_tuning import (
    MOUSE_PRESS_RATIO,
    MOUSE_RELEASE_RATIO,
    MOUSE_THRESHOLD_DIVISOR,
    KEYBOARD_PRESS_RATIO,
    KEYBOARD_RELEASE_RATIO,
)


ROOT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = ROOT_DIR / "config.json"

def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)



# Windows mouse_event flags.
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
WHEEL_DELTA = 120


def update_scroll_gesture(hand_landmarks, state: dict) -> str | None:
    """Scroll continuously while a stable thumbs-up/down pose is held."""
    points = hand_landmarks.landmark
    wrist = points[0]
    thumb_ip = points[3]
    thumb_tip = points[4]

    def distance_from_wrist(point) -> float:
        return math.hypot(point.x - wrist.x, point.y - wrist.y)

    # The four non-thumb fingers must be curled toward the palm.
    curled = all(
        distance_from_wrist(points[tip]) < distance_from_wrist(points[pip]) * 0.96
        for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))
    )
    thumb_extended = (
        distance_from_wrist(thumb_tip)
        > distance_from_wrist(thumb_ip) * 1.12
    )

    direction = None
    vertical_delta = thumb_ip.y - thumb_tip.y
    if curled and thumb_extended:
        if vertical_delta > 0.045:
            direction = "up"
        elif vertical_delta < -0.045:
            direction = "down"

    now = time.perf_counter()
    if direction is None:
        state.update(
            candidate=None, frames=0, direction=None,
            started_at=None, last_time=None, wheel_remainder=0.0,
        )
        return None

    if state.get("candidate") == direction:
        state["frames"] = state.get("frames", 0) + 1
    else:
        state.update(
            candidate=direction, frames=1, direction=None,
            started_at=None, last_time=None, wheel_remainder=0.0,
        )

    # A short confirmation period filters accidental poses.
    if state["frames"] < 5:
        return None

    if state.get("started_at") is None:
        state["started_at"] = now
        state["last_time"] = now
        state["direction"] = direction
        return direction

    dt = max(0.0, min(0.05, now - state["last_time"]))
    held_for = max(0.0, now - state["started_at"])
    state["last_time"] = now

    # Accelerate smoothly from 2.5 to 18 wheel notches per second.
    acceleration_time = 3.0
    progress = min(1.0, held_for / acceleration_time)
    notches_per_second = 2.5 + 15.5 * progress
    wheel_units = notches_per_second * WHEEL_DELTA * dt
    wheel_units += state.get("wheel_remainder", 0.0)
    whole_units = int(wheel_units)
    state["wheel_remainder"] = wheel_units - whole_units

    if whole_units:
        delta = whole_units if direction == "up" else -whole_units
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, delta, 0)

    return direction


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
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_MODIFIERS = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "win": 0x5B}

def send_key_event(virtual_key: int, key_up: bool = False) -> bool:
    """Send a single key-down or key-up event."""
    user32 = ctypes.windll.user32
    event = INPUT()
    event.type = INPUT_KEYBOARD
    event.union.ki = KEYBDINPUT(
        virtual_key, 0, KEYEVENTF_KEYUP if key_up else 0, 0, 0
    )
    user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = ctypes.c_uint
    return user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT)) == 1


def send_hotkey(*virtual_keys: int) -> bool:
    """Press a key combination, releasing keys in reverse order."""
    if not virtual_keys:
        return False
    user32 = ctypes.windll.user32
    events = (INPUT * (len(virtual_keys) * 2))()
    count = 0
    for vk in virtual_keys:
        events[count].type = INPUT_KEYBOARD
        events[count].union.ki = KEYBDINPUT(vk, 0, 0, 0, 0)
        count += 1
    for vk in reversed(virtual_keys):
        events[count].type = INPUT_KEYBOARD
        events[count].union.ki = KEYBDINPUT(vk, 0, KEYEVENTF_KEYUP, 0, 0)
        count += 1
    user32.SendInput.argtypes = [ctypes.c_uint, ctypes.POINTER(INPUT), ctypes.c_int]
    user32.SendInput.restype = ctypes.c_uint
    return user32.SendInput(count, events, ctypes.sizeof(INPUT)) == count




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

        # Win32 reports physical pixels while Tk may use DPI-scaled
        # logical pixels. Keep both coordinate spaces and translate hand
        # positions at the input boundary; do not change process-wide DPI.
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.root = tk.Tk()
        self.width = self.root.winfo_screenwidth()
        self.height = self.root.winfo_screenheight()
        self.scale_x = self.width / max(1, screen_width)
        self.scale_y = self.height / max(1, screen_height)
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
        self.caps_lock = False
        self.keyboard_mode = "letters"  # letters, numbers, symbols
        self.pending_modifiers = set()
        self.view = "keyboard"  # keyboard or apps
        self.apps = []
        self.apps_page = 0
        self.apps_per_page = 25
        self.search_query = ""
        self.search_active = False
        self.app_sort_mode = "usage"
        self._usage_counts = {}
        self.hovered_key = None
        self.left_hovered_key = None
        self.flash_tokens = {}
        self.flash_counter = 0
        self.pointer_items = {}
        self.pointer_positions = {}
        self.keys = []
        self.key_items = {}

        self.root.withdraw()
        self.root.overrideredirect(True)
        self.root.configure(bg=self.WINDOW_COLOR)

        # Independent click-through overlay for the left-hand cursor.
        self.pointer_window = tk.Toplevel(self.root)
        self.pointer_window.overrideredirect(True)
        self.pointer_window.attributes("-topmost", True)
        self.pointer_window.configure(bg="#010203")
        try:
            self.pointer_window.attributes("-transparentcolor", "#010203")
        except tk.TclError:
            pass
        self.pointer_canvas = tk.Canvas(
            self.pointer_window, width=28, height=28,
            bg="#010203", highlightthickness=0, bd=0,
        )
        self.pointer_canvas.pack()
        self.pointer_canvas.create_oval(
            5, 5, 23, 23, fill="#ffcf5a", outline="white", width=2,
        )
        self.pointer_window.geometry("28x28+0+0")
        self.pointer_window.withdraw()
        self.pointer_window.update_idletasks()
        try:
            hwnd = self.pointer_window.winfo_id()
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_TOOLWINDOW = 0x00000080
            WS_EX_NOACTIVATE = 0x08000000
            get_style = getattr(ctypes.windll.user32, "GetWindowLongPtrW", ctypes.windll.user32.GetWindowLongW)
            set_style = getattr(ctypes.windll.user32, "SetWindowLongPtrW", ctypes.windll.user32.SetWindowLongW)
            get_style.restype = ctypes.c_ssize_t
            get_style.argtypes = [ctypes.c_void_p, ctypes.c_int]
            set_style.restype = ctypes.c_ssize_t
            set_style.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
            style = get_style(hwnd, GWL_EXSTYLE)
            set_style(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
        except Exception:
            pass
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

    def _release_modifiers(self) -> None:
        """Release every modifier currently held by the virtual keyboard."""
        for name in tuple(self.pending_modifiers):
            send_key_event(VK_MODIFIERS[name], key_up=True)
        self.pending_modifiers.clear()

    def _press_with_held_modifiers(self, virtual_key: int) -> bool:
        """Tap a key while real modifier key-down states are active, then release them."""
        success = send_keyboard_input(virtual_key=virtual_key)
        self._release_modifiers()
        self._draw()
        return success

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

    def _scan_installed_apps(self) -> None:
        """Load installed apps exposed by the Windows Start menu."""
        found = {}
        # Classic desktop applications and shortcuts.
        start_menu_dirs = [
            Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
            Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft/Windows/Start Menu/Programs",
        ]
        for folder in start_menu_dirs:
            if not folder.is_dir():
                continue
            try:
                for shortcut in folder.rglob("*.lnk"):
                    name = shortcut.stem.strip()
                    if name:
                        found.setdefault(name.casefold(), {
                            "name": name, "target": str(shortcut),
                            "target_path": "", "kind": "shortcut",
                        })
            except OSError:
                pass

        # Resolve .lnk targets in one built-in Windows Script Host pass.
        try:
            resolve_command = (
                "$ws = New-Object -ComObject WScript.Shell; "
                "$roots = @($env:APPDATA + '\\Microsoft\\Windows\\Start Menu\\Programs', "
                "$env:ProgramData + '\\Microsoft\\Windows\\Start Menu\\Programs'); "
                "$items = @(); foreach ($root in $roots) { "
                "if (Test-Path -LiteralPath $root) { "
                "Get-ChildItem -LiteralPath $root -Filter '*.lnk' -File -Recurse -ErrorAction SilentlyContinue | "
                "ForEach-Object { $link = $ws.CreateShortcut($_.FullName); "
                "$items += [pscustomobject]@{ Shortcut=$_.FullName; Target=$link.TargetPath } } } }; "
                "ConvertTo-Json -InputObject $items -Compress"
            )
            resolved = subprocess.run(
                ["powershell", "-NoProfile", "-Command", resolve_command],
                capture_output=True, text=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                encoding="utf-8", errors="replace",
            )
            if resolved.returncode == 0 and resolved.stdout.strip():
                entries = json.loads(resolved.stdout)
                if isinstance(entries, dict):
                    entries = [entries]
                targets_by_shortcut = {
                    str(entry.get("Shortcut", "")).casefold(): str(entry.get("Target", "")).strip()
                    for entry in entries
                }
                for app in found.values():
                    if app.get("kind") == "shortcut":
                        app["target_path"] = targets_by_shortcut.get(app["target"].casefold(), "")
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError, TypeError):
            pass

        # Packaged/UWP apps are also listed by Windows Start.
        try:
            command = (
                "Get-StartApps | Select-Object Name,AppID | "
                "ConvertTo-Json -Compress"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-Command", command],
                capture_output=True, text=True, timeout=12,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                encoding="utf-8", errors="replace",
            )
            if result.returncode == 0 and result.stdout.strip():
                entries = json.loads(result.stdout)
                if isinstance(entries, dict):
                    entries = [entries]
                for entry in entries:
                    name = str(entry.get("Name", "")).strip()
                    app_id = str(entry.get("AppID", "")).strip()
                    if name and app_id:
                        found.setdefault(name.casefold(), {"name": name, "target": app_id, "kind": "app"})
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError, TypeError):
            pass

        self.apps = list(found.values())
        self._usage_counts = self._read_windows_app_usage()
        self.apps_page = min(self.apps_page, max(0, (len(self._filtered_apps()) - 1) // self.apps_per_page))

    def _open_app(self, app: dict) -> bool:
        """Launch a selected Start-menu shortcut or packaged Windows app."""
        try:
            if app["kind"] == "app":
                os.startfile("shell:AppsFolder\\" + app["target"])
            else:
                os.startfile(app["target"])
            self.root.withdraw()
            self.visible = False
            self.view = "keyboard"
            print(f"Запуск приложения: {app['name']}")
            return True
        except (OSError, AttributeError) as error:
            print(f"Не удалось запустить {app['name']}: {error}")
            return False

    def _read_windows_app_usage(self) -> list:
        """Read per-user Windows UserAssist execution statistics."""
        records = []
        base = r"Software\Microsoft\Windows\CurrentVersion\Explorer\UserAssist"
        relevant_guids = {
            "{cebff5cd-ace2-4f4f-9178-9926f41749ea}",
            "{f4e57c4b-2036-45f0-a9ab-443bcfe33d9f}",
        }
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, base) as root:
                for index in range(winreg.QueryInfoKey(root)[0]):
                    try:
                        guid = winreg.EnumKey(root, index)
                        if guid.casefold() not in relevant_guids:
                            continue
                        count_path = base + "\\" + guid + r"\Count"
                        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, count_path) as key:
                            for value_index in range(winreg.QueryInfoKey(key)[1]):
                                try:
                                    encoded, data, kind = winreg.EnumValue(key, value_index)
                                    if kind != winreg.REG_BINARY or not isinstance(data, bytes) or len(data) < 16:
                                        continue
                                    decoded = codecs.decode(encoded, "rot_13").casefold().replace("/", "\\").strip()
                                    if decoded.startswith("ueme_runpath:"):
                                        decoded = decoded[len("ueme_runpath:"):]
                                    elif decoded.startswith("ueme_runpidl:"):
                                        decoded = decoded[len("ueme_runpidl:"):]
                                    else:
                                        continue
                                    if not decoded or decoded.startswith("ueme_"):
                                        continue
                                    records.append({
                                        "path": decoded.strip('"'),
                                        "runs": struct.unpack_from("<I", data, 4)[0],
                                        "focus_count": struct.unpack_from("<I", data, 8)[0],
                                        "focus_ms": struct.unpack_from("<I", data, 12)[0],
                                        "is_shortcut": guid.casefold() == "{f4e57c4b-2036-45f0-a9ab-443bcfe33d9f}",
                                    })
                                except (OSError, ValueError, TypeError, struct.error):
                                    continue
                    except OSError:
                        continue
        except OSError:
            pass
        return records

    @staticmethod
    def _usage_normalize(value: str) -> str:
        return "".join(ch for ch in str(value).casefold() if ch.isalnum())

    def _app_usage_stats(self, app: dict) -> tuple:
        """Match Start-menu apps to UserAssist records and return usage metrics."""
        name = str(app.get("name", "")).casefold().strip()
        target = str(app.get("target", "")).casefold().replace("/", "\\").strip()
        target_base = target.rsplit("\\", 1)[-1]
        target_stem = target_base.rsplit(".", 1)[0]
        resolved_target = str(app.get("target_path", "")).casefold().replace("/", "\\").strip()
        resolved_base = resolved_target.rsplit("\\", 1)[-1]
        resolved_stem = resolved_base.rsplit(".", 1)[0]
        candidates = {
            self._usage_normalize(name),
            self._usage_normalize(target),
            self._usage_normalize(target_base),
            self._usage_normalize(target_stem),
            self._usage_normalize(resolved_target),
            self._usage_normalize(resolved_base),
            self._usage_normalize(resolved_stem),
        }
        if app.get("kind") == "shortcut":
            shortcut = Path(target)
            candidates.add(self._usage_normalize(shortcut.name))
            candidates.add(self._usage_normalize(shortcut.stem))
        candidates.discard("")

        best = (0, 0, 0)
        for record in self._usage_counts:
            path = record["path"]
            path_base = path.replace("/", "\\").rsplit("\\", 1)[-1]
            path_stem = path_base.rsplit(".", 1)[0]
            path_norm = self._usage_normalize(path)
            base_norm = self._usage_normalize(path_base)
            stem_norm = self._usage_normalize(path_stem)
            matched = (
                path_norm in candidates
                or base_norm in candidates
                or stem_norm in candidates
                or any(candidate and (path_norm.endswith(candidate) or candidate in path_norm)
                       for candidate in candidates if len(candidate) >= 5)
            )
            if matched:
                score = (record["runs"], record["focus_ms"], record["focus_count"])
                if score > best:
                    best = score
        return best

    def _filtered_apps(self):
        query = self.search_query.casefold().strip()
        apps = self.apps
        if query:
            apps = [app for app in apps
                    if query in app["name"].casefold()
                    or any(query in alias for alias in app.get("aliases", ()))]
        if self.app_sort_mode == "usage":
            usage = {id(app): self._app_usage_stats(app) for app in apps}
            return sorted(
                apps,
                key=lambda app: (
                    -usage[id(app)][0],
                    -usage[id(app)][1],
                    -usage[id(app)][2],
                    app["name"].casefold(),
                ),
            )
        return sorted(apps, key=lambda app: app["name"].casefold())

    def _build_keys(self) -> None:
        """Build the active keyboard or installed-app view."""
        self.keys = []
        kw = self.key_width
        gap = self.KEY_GAP

        tab_y = round(self.height * 0.055)
        tab_h = max(34, round(self.height * 0.065))
        tab_w = min(round(self.width * 0.22), max(150, round(self.width * 0.16)))
        tab_gap = max(10, round(self.width * 0.012))
        tab_x = round(self.width * 0.025)

        # Never show a tab for the view that is already open.
        if self.view == "keyboard":
            tabs = [("▦  ПРИЛОЖЕНИЯ", ("tab", "apps"))]
        else:
            tabs = [("⌨  КЛАВИАТУРА", ("tab", "keyboard"))]
        for label, action in tabs:
            self.keys.append({
                "label": label, "action": action,
                "x1": tab_x, "y1": tab_y, "x2": tab_x + tab_w, "y2": tab_y + tab_h,
            })
            tab_x += tab_w + tab_gap

        if self.view == "apps":
            filtered_apps = self._filtered_apps()
            top = round(self.height * 0.245)
            bottom = round(self.height * 0.835)
            columns, rows = 5, 5
            margin = round(self.width * 0.03)
            card_gap_x = max(6, round(self.width * 0.01))
            card_gap_y = max(5, round(self.height * 0.01))
            slot_w = (self.width - 2 * margin - (columns - 1) * card_gap_x) // columns
            slot_h = (bottom - top - (rows - 1) * card_gap_y) // rows
            card_w = round(slot_w * 0.96)
            card_h = round(slot_h * 0.94)
            page_count = max(1, (len(filtered_apps) + self.apps_per_page - 1) // self.apps_per_page)
            self.apps_page = min(self.apps_page, page_count - 1)
            start = self.apps_page * self.apps_per_page
            page_apps = filtered_apps[start:start + self.apps_per_page]

            search_w = min(round(self.width * 0.72), round(self.width * 0.62))
            search_h = max(38, round(self.height * 0.065))
            self.keys.append({
                "label": ("ПОИСК: " + self.search_query) if self.search_query else "ПОИСК ПРИЛОЖЕНИЙ",
                "action": ("search",), "x1": (self.width - search_w) // 2, "y1": round(self.height * 0.145),
                "x2": (self.width + search_w) // 2, "y2": round(self.height * 0.145) + search_h,
            })
            if not filtered_apps:
                message = "Ничего не найдено" if self.search_query else "Установленные приложения не найдены"
                self.keys.append({
                    "label": message, "action": ("noop",),
                    "x1": margin, "y1": top, "x2": self.width - margin, "y2": top + card_h,
                })
            for i, app in enumerate(page_apps):
                row, col = divmod(i, columns)
                slot_x = margin + col * (slot_w + card_gap_x)
                slot_y = top + row * (slot_h + card_gap_y)
                x1 = slot_x + (slot_w - card_w) // 2
                y1 = slot_y + (slot_h - card_h) // 2
                usage_count = self._app_usage_stats(app)[0]
                self.keys.append({
                    "label": app["name"], "action": ("launch_app", self.apps.index(app)),
                    "usage_count": usage_count,
                    "x1": x1, "y1": y1, "x2": x1 + card_w, "y2": y1 + card_h,
                })
            nav_y = round(self.height * 0.88)
            nav_h = max(38, round(self.height * 0.07))
            nav_w = max(130, round(self.width * 0.12))
            sort_label = "ЧАСТО ИСПОЛЬЗУЕМЫЕ" if self.app_sort_mode == "usage" else "ПО АЛФАВИТУ"
            sort_w = min(round(self.width * 0.30), round(self.width * 0.34))
            self.keys.append({
                "label": sort_label, "action": ("sort_apps",),
                "x1": self.width - margin - sort_w, "y1": round(self.height * 0.145),
                "x2": self.width - margin, "y2": round(self.height * 0.145) + search_h,
            })
            self.keys.extend([
                {"label": "← НАЗАД", "action": ("apps_page", -1),
                 "x1": margin, "y1": nav_y, "x2": margin + nav_w, "y2": nav_y + nav_h},
                {"label": f"{self.apps_page + 1} / {page_count}", "action": ("noop",),
                 "x1": self.width // 2 - nav_w // 2, "y1": nav_y,
                 "x2": self.width // 2 + nav_w // 2, "y2": nav_y + nav_h},
                {"label": "ДАЛЕЕ →", "action": ("apps_page", 1),
                 "x1": self.width - margin - nav_w, "y1": nav_y,
                 "x2": self.width - margin, "y2": nav_y + nav_h},
            ])
            return

        if self.search_active:
            self.canvas.create_text(
                self.width // 2, round(self.height * 0.135),
                text="ПОИСК: " + (self.search_query or "введите название приложения"),
                fill="#ffffff", font=("Segoe UI", self.title_font_size + 5, "bold"),
            )

        row_y = (
            round(self.height * 0.15),
            round(self.height * 0.34),
            round(self.height * 0.53),
        )

        def add_row(items, y, centered=True):
            widths = [item[2] if len(item) > 2 else kw for item in items]
            total = sum(widths) + gap * (len(items) - 1)
            x = self._center_start(total) if centered else round(self.width * 0.025)
            for item, width in zip(items, widths):
                label, action = item[0], item[1]
                x = self._add_key(label, action, x, y, width)

        if self.keyboard_mode == "letters":
            rows = {
                "EN": ("qwertyuiop", "asdfghjkl", "zxcvbnm"),
                "RU": ("ёйцукенгшщзхъ", "фывапролджэ", "ячсмитьбю"),
            }
            chars_rows = rows[self.language]
            for row_index, chars in enumerate(chars_rows):
                items = []
                if row_index == 2:
                    items.append(("⇧", ("modifier", "shift"), round(kw * 1.25)))
                for char in chars:
                    upper = self.shift or self.caps_lock
                    label = char.upper() if upper else char
                    items.append((label, ("char", char), kw))
                if row_index == 2:
                    items.append(("⌫", ("backspace",), round(kw * 1.25)))
                add_row(items, row_y[row_index])
        elif self.keyboard_mode == "numbers":
            rows = (("1234567890", row_y[0]), ("@#$%&-*+()", row_y[1]), ("'\":;!?/", row_y[2]))
            for chars, y in rows:
                add_row([(char, ("char", char), kw) for char in chars], y)
        else:
            rows = (("~`|•√π÷×¶∆", row_y[0]), ("£¢€¥^°={}\\", row_y[1]), ("%©®™✓[]<>", row_y[2]))
            for chars, y in rows:
                add_row([(char, ("char", char), kw) for char in chars], y)

        arrow_y = round(self.height * 0.70)
        arrow_width = round(kw * 1.0)
        arrow_gap = max(gap, round(kw * 0.12))
        arrow_items = [
            ("CTRL", ("modifier", "ctrl"), round(kw * 1.05)),
            ("WIN", ("modifier", "win"), round(kw * 1.05)),
            ("ALT", ("modifier", "alt"), round(kw * 1.05)),
            ("TAB", ("vk", 0x09), round(kw * 1.05)),
            ("←", ("arrow", VK_LEFT), arrow_width), ("↑", ("arrow", VK_UP), arrow_width),
            ("↓", ("arrow", VK_DOWN), arrow_width), ("→", ("arrow", VK_RIGHT), arrow_width),
        ]
        arrow_total = len(arrow_items) * arrow_width + (len(arrow_items) - 1) * arrow_gap
        arrow_x = self._center_start(arrow_total)
        for label, action, width in arrow_items:
            self._add_key(label, action, arrow_x, arrow_y, width)
            arrow_x += width + arrow_gap

        bottom_y = round(self.height * 0.84)
        mode_label = "?123" if self.keyboard_mode == "letters" else ("ABC" if self.keyboard_mode == "symbols" else "=\\<")
        bottom = [
            (mode_label, ("mode",), round(kw * 1.15)),
            ("🌐" if self.language == "EN" else "РУ", ("language",), round(kw * 1.0)),
            (",", ("char", ","), round(kw * 0.65)),
            ("SPACE", ("char", " "), round(kw * 4.0)),
            (".", ("char", "."), round(kw * 0.65)),
            ("ГОТОВО" if self.search_active else "↵",
             ("search_done",) if self.search_active else ("enter",), round(kw * 1.35 if self.search_active else kw * 1.15)),
        ]
        add_row(bottom, bottom_y)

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
        title = "GESTURECONTROL  ·  ВЫБЕРИТЕ ПРИЛОЖЕНИЕ" if self.view == "apps" else "GESTURECONTROL  ·  TOUCH TO TYPE"
        self.canvas.create_text(
            18, 22, text=title, anchor="w",
            fill="#cbd5e1", font=("Segoe UI", self.title_font_size, "bold"),
        )
        self._build_keys()

        for index, key in enumerate(self.keys):
            right_hovered = index == self.hovered_key
            left_hovered = index == self.left_hovered_key
            selected_tab = key["action"][0] == "tab" and key["action"][1] == self.view
            selected_modifier = (
                key["action"][0] == "modifier"
                and key["action"][1] in self.pending_modifiers
            )
            fill = "#35d05b" if index in self.flash_tokens else (
                "#e2e8f0" if right_hovered else
                ("#416b55" if selected_modifier else ("#405a73" if selected_tab else "#29384a"))
            )
            outline = "#ffffff" if left_hovered else "#536477"
            rect = self.canvas.create_rectangle(
                key["x1"], key["y1"], key["x2"], key["y2"],
                fill=fill, stipple="gray50" if right_hovered else "",
                outline=outline, width=3 if left_hovered else 1,
            )
            action_kind = key["action"][0]
            is_app_card = self.view == "apps" and action_kind == "launch_app"
            is_tab = action_kind == "tab"
            is_navigation = action_kind == "apps_page"
            is_search = action_kind == "search"
            if is_app_card:
                font_size = max(9, min(13, round(self.key_font_size * 0.34)))
            elif is_tab or is_search:
                font_size = max(11, min(18, round(self.key_font_size * 0.56)))
            elif is_navigation:
                font_size = max(10, min(15, round(self.key_font_size * 0.46)))
            else:
                font_size = self.key_font_size
            label = key["label"]
            if is_app_card:
                available_width = max(36, key["x2"] - key["x1"] - 22)
                chars_per_line = max(7, int(available_width / max(6, font_size * 0.53)))
                lines = textwrap.wrap(label, width=chars_per_line, break_long_words=True)
                max_lines = max(2, int((key["y2"] - key["y1"] - 18) / (font_size * 1.35)))
                if len(lines) > max_lines:
                    lines = lines[:max_lines]
                    lines[-1] = lines[-1][:max(1, chars_per_line - 1)] + "…"
                if self.app_sort_mode == "usage" and len(lines) < max_lines:
                    count = key.get("usage_count", 0)
                    lines.append(f"{count} запусков")
                label = "\n".join(lines)
            text = self.canvas.create_text(
                (key["x1"] + key["x2"]) // 2,
                (key["y1"] + key["y2"]) // 2,
                text=label,
                fill="#f3f6fa",
                width=max(36, key["x2"] - key["x1"] - 20),
                justify="center",
                font=("Segoe UI", font_size, "bold"),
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

    def _to_canvas_point(self, screen_x: int, screen_y: int):
        return (
            round((screen_x - self.x) * self.scale_x),
            round((screen_y - self.y) * self.scale_y),
        )

    def _key_index_at(self, screen_x: int, screen_y: int):
        if not self.visible:
            return None
        local_x, local_y = self._to_canvas_point(screen_x, screen_y)
        for index, key in enumerate(self.keys):
            if (
                key["x1"] <= local_x <= key["x2"]
                and key["y1"] <= local_y <= key["y2"]
            ):
                return index
        return None

    def update_pointer(self, screen_x: int, screen_y: int, pointer_id: str = "right") -> None:
        if pointer_id == "left":
            pointer_x = round(screen_x * self.scale_x) - 14
            pointer_y = round(screen_y * self.scale_y) - 14
            self.pointer_window.geometry(f"28x28+{pointer_x}+{pointer_y}")
            if not self.pointer_window.winfo_viewable():
                self.pointer_window.deiconify()
                self.pointer_window.lift()
            if not self.visible:
                return

        if not self.visible:
            return
        px, py = self._to_canvas_point(screen_x, screen_y)
        self.pointer_positions[pointer_id] = (px, py)

        # Move the yellow left-hand marker on the keyboard canvas itself.
        # Updating pointer_positions alone only affected the next full redraw,
        # so the visible marker stayed at its initial coordinates.
        if pointer_id == "left":
            pointer_item = self.pointer_items.get("left")
            if pointer_item is None:
                pointer_item = self.canvas.create_oval(
                    px - 8, py - 8, px + 8, py + 8,
                    fill="#ffcf5a", outline="white", width=2,
                )
                self.pointer_items["left"] = pointer_item
            else:
                self.canvas.coords(
                    pointer_item, px - 8, py - 8, px + 8, py + 8
                )
            self.canvas.tag_raise(pointer_item)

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

    def hide_left_pointer(self) -> None:
        try:
            self.pointer_window.withdraw()
        except tk.TclError:
            pass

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

        if kind == "tab":
            self._release_modifiers()
            self.view = action[1]
            self.search_active = False
            if self.view == "apps":
                self.apps_page = 0
                self._scan_installed_apps()
            self.hovered_key = None
            self.left_hovered_key = None
            self._draw()
            return True
        if kind == "modifier":
            modifier = action[1]
            virtual_key = VK_MODIFIERS[modifier]
            if modifier in self.pending_modifiers:
                success = send_key_event(virtual_key, key_up=True)
                self.pending_modifiers.remove(modifier)
            else:
                success = send_key_event(virtual_key, key_up=False)
                if success:
                    self.pending_modifiers.add(modifier)
            self._draw()
            return success
        if kind == "hotkey":
            names = action[1:]
            key_map = {"tab": 0x09, "f4": 0x73}
            key = key_map.get(names[-1], ord(names[-1].upper()) if len(names[-1]) == 1 else None)
            if key is None:
                return False
            already_held = set(self.pending_modifiers)
            temporary = [name for name in names[:-1] if name not in already_held]
            if temporary:
                send_hotkey(*([VK_MODIFIERS[name] for name in temporary] + [key]))
            else:
                send_keyboard_input(virtual_key=key)
            self._release_modifiers()
            self._draw()
            return True
        if kind == "vk":
            return self._press_with_held_modifiers(action[1])
        if kind == "search":
            self.search_active = True
            self.view = "keyboard"
            self._draw()
            return True
        if kind == "search_done":
            self.search_active = False
            self.view = "apps"
            self.apps_page = 0
            self._scan_installed_apps()
            self._draw()
            return True
        if kind == "launch_app":
            if 0 <= action[1] < len(self.apps):
                return self._open_app(self.apps[action[1]])
            return False
        if kind == "sort_apps":
            self.app_sort_mode = "alphabetical" if self.app_sort_mode == "usage" else "usage"
            self.apps_page = 0
            self._draw()
            return True
        if kind == "apps_page":
            filtered_apps = self._filtered_apps()
            page_count = max(1, (len(filtered_apps) + self.apps_per_page - 1) // self.apps_per_page)
            self.apps_page = max(0, min(page_count - 1, self.apps_page + action[1]))
            self._draw()
            return True
        if kind == "noop":
            return True
        if kind == "char":
            character = action[1]
            if self.search_active:
                self.search_query += character.upper() if self.shift or self.caps_lock else character
                if self.shift:
                    self.shift = False
                self._draw()
                return True
            if self.shift or self.caps_lock or "shift" in self.pending_modifiers:
                character = character.upper()
            if self.pending_modifiers and len(character) == 1 and character.isascii() and character.isalnum():
                success = self._press_with_held_modifiers(ord(character.upper()))
            elif self.pending_modifiers:
                # Unicode input cannot be combined reliably with held virtual modifiers.
                self._release_modifiers()
                success = send_keyboard_input(key=character)
            else:
                success = send_keyboard_input(key=character)
            if self.shift:
                self.shift = False
            self._draw()
            return success
        if kind == "backspace":
            if self.search_active:
                self.search_query = self.search_query[:-1]
                self._draw()
                return True
            return self._press_with_held_modifiers(VK_BACK)
        if kind == "enter":
            if self.search_active:
                self.search_active = False
                self.view = "apps"
                self.apps_page = 0
                self._draw()
                return True
            return self._press_with_held_modifiers(VK_RETURN)
        if kind == "arrow":
            return self._press_with_held_modifiers(action[1])
        if kind == "mode":
            if self.keyboard_mode == "letters":
                self.keyboard_mode = "numbers"
            elif self.keyboard_mode == "numbers":
                self.keyboard_mode = "symbols"
            else:
                self.keyboard_mode = "letters"
            self.shift = False
            self._draw()
            return True
        if kind == "language":
            self.language = "RU" if self.language == "EN" else "EN"
            self._draw()
            return True
        return False

    def toggle(self) -> None:
        if self.visible:
            self._release_modifiers()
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
        self._release_modifiers()
        try:
            self.pointer_window.destroy()
        except tk.TclError:
            pass
        try:
            self.root.destroy()
        except tk.TclError:
            pass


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
