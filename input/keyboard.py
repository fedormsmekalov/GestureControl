MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010

import ctypes
import codecs
import json
import math
import os
import subprocess
import shutil
import textwrap
import sys
import time
import winreg
from pathlib import Path

try:
    import tkinter as tk
except ImportError:
    tk = None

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
