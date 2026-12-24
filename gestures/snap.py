"""Распознавание щелчка пальцами."""
import math

PREPARATION_THUMB_RATIO = 0.38
PREPARATION_RING_RATIO = 0.55
FOLDED_RING_RATIO = 1.45
THUMB_SEPARATION_RATIO = 0.10
RING_APPROACH_RATIO = 0.15
MIN_THUMB_CHANGE_RATIO = 0.12
MIN_RING_CHANGE_RATIO = 0.16
MAX_PREPARATION_FRAMES = 12
COOLDOWN_FRAMES = 8


def distance(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)


def reset_snap_gesture(state):
    state.clear()
    state.update({
        "prepared": False, "preparation_age": 0,
        "start_thumb_distance": 0.0, "start_ring_distance": 0.0,
        "previous_thumb_distance": None, "previous_ring_distance": None,
        "cooldown": 0,
    })


def detect_finger_snap(hand_landmarks, state):
    """Вернуть True, если обнаружен щелчок пальцами."""
    if not state:
        reset_snap_gesture(state)
    points = hand_landmarks.landmark
    scale = distance(points[0], points[9])
    if scale <= 1e-6:
        reset_snap_gesture(state)
        return False

    thumb_distance = distance(points[4], points[12])
    ring_distance = distance(points[12], points[16])
    ring_to_wrist = distance(points[16], points[0])

    if ring_to_wrist > FOLDED_RING_RATIO * scale:
        state["prepared"] = False
        state["preparation_age"] = 0
        state["previous_thumb_distance"] = thumb_distance
        state["previous_ring_distance"] = ring_distance
        if state["cooldown"]:
            state["cooldown"] -= 1
        return False

    if state["cooldown"]:
        state["cooldown"] -= 1
        state["previous_thumb_distance"] = thumb_distance
        state["previous_ring_distance"] = ring_distance
        return False

    if not state["prepared"]:
        if thumb_distance <= PREPARATION_THUMB_RATIO * scale and ring_distance >= PREPARATION_RING_RATIO * scale:
            state["prepared"] = True
            state["preparation_age"] = 0
            state["start_thumb_distance"] = thumb_distance
            state["start_ring_distance"] = ring_distance
        state["previous_thumb_distance"] = thumb_distance
        state["previous_ring_distance"] = ring_distance
        return False

    state["preparation_age"] += 1
    previous_thumb = state["previous_thumb_distance"]
    previous_ring = state["previous_ring_distance"]
    state["previous_thumb_distance"] = thumb_distance
    state["previous_ring_distance"] = ring_distance

    if state["preparation_age"] > MAX_PREPARATION_FRAMES:
        state["prepared"] = False
        return False
    if previous_thumb is None or previous_ring is None:
        return False

    thumb_increased = thumb_distance - state["start_thumb_distance"]
    ring_decreased = state["start_ring_distance"] - ring_distance
    fast_thumb_change = thumb_distance - previous_thumb
    fast_ring_change = previous_ring - ring_distance
    snapped = (
        thumb_increased >= THUMB_SEPARATION_RATIO * scale
        and ring_decreased >= RING_APPROACH_RATIO * scale
        and fast_thumb_change >= MIN_THUMB_CHANGE_RATIO * scale
        and fast_ring_change >= MIN_RING_CHANGE_RATIO * scale
    )
    if snapped:
        state["prepared"] = False
        state["preparation_age"] = 0
        state["cooldown"] = COOLDOWN_FRAMES
        return True

    if thumb_distance > PREPARATION_THUMB_RATIO * scale * 1.8 and ring_distance > state["start_ring_distance"]:
        state["prepared"] = False
        state["preparation_age"] = 0
    return False
