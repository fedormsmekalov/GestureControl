"""Hand-pose based continuous scrolling."""
import ctypes
import math
import time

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


