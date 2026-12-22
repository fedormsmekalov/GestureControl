"""
Click and pinch sensitivity settings for GestureControl.

Run the main application with: python main.py
Run this file to print the current values to share for tuning:
    python click_tuning.py

All ratios are multiplied by the detected hand scale, except mouse ratios,
which are additionally divided by MOUSE_THRESHOLD_DIVISOR to preserve the
current behavior.
"""

# Mouse clicks: thumb + index (left click), thumb + pinky (right click).
MOUSE_PRESS_RATIO = 0.34
MOUSE_RELEASE_RATIO = 0.46
MOUSE_THRESHOLD_DIVISOR = 3.0

# Virtual keyboard: thumb + index.
KEYBOARD_PRESS_RATIO = 0.26
KEYBOARD_RELEASE_RATIO = 0.36


def print_settings() -> None:
    print("GestureControl — click tuning settings")
    print("--------------------------------------")
    print(f"MOUSE_PRESS_RATIO = {MOUSE_PRESS_RATIO}")
    print(f"MOUSE_RELEASE_RATIO = {MOUSE_RELEASE_RATIO}")
    print(f"MOUSE_THRESHOLD_DIVISOR = {MOUSE_THRESHOLD_DIVISOR}")
    print(f"KEYBOARD_PRESS_RATIO = {KEYBOARD_PRESS_RATIO}")
    print(f"KEYBOARD_RELEASE_RATIO = {KEYBOARD_RELEASE_RATIO}")
    print()
    print("Send these values back when you want me to adjust sensitivity.")


if __name__ == "__main__":
    print_settings()
