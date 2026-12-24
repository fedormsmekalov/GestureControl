"""Распознавание кулака и раскрытой ладони."""
import math

FIST_FRAMES = 7
OPEN_FRAMES = 5
FINGER_CURL_RATIO = 0.82
THUMB_FOLD_RATIO = 0.95
FINGERS = ((6, 8), (10, 12), (14, 16), (18, 20))


def distance(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)


def reset_fist_gesture(state):
    state["closed"] = False
    state["fist_frames"] = 0
    state["open_frames"] = 0


def update_fist_gesture(hand_landmarks, state):
    """Вернуть 'closed', 'opened' или None при устойчивой смене жеста."""
    points = hand_landmarks.landmark
    wrist = points[0]
    curled = 0
    for pip_index, tip_index in FINGERS:
        if distance(points[tip_index], wrist) < distance(points[pip_index], wrist) * FINGER_CURL_RATIO:
            curled += 1

    thumb_folded = distance(points[4], points[5]) < distance(points[2], points[5]) * THUMB_FOLD_RATIO
    is_fist = curled >= 4 and thumb_folded

    if is_fist:
        state["open_frames"] = 0
        state["fist_frames"] += 1
        if not state["closed"] and state["fist_frames"] >= FIST_FRAMES:
            state["closed"] = True
            state["fist_frames"] = 0
            return "closed"
    else:
        state["fist_frames"] = 0
        state["open_frames"] += 1
        if state["closed"] and state["open_frames"] >= OPEN_FRAMES:
            state["closed"] = False
            state["open_frames"] = 0
            return "opened"
    return None
