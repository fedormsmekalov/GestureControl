from gestures.base import Gesture


class OpenPalmGesture(Gesture):
    """Detect an open palm using MediaPipe hand landmarks."""

    FINGER_TIPS = (8, 12, 16, 20)
    FINGER_PIPS = (6, 10, 14, 18)

    def __init__(self, thumb_min_distance: float = 0.08):
        self.thumb_min_distance = thumb_min_distance

    def detect(self, hand_landmarks) -> bool:
        points = hand_landmarks.landmark

        four_fingers_open = all(
            points[tip].y < points[pip].y
            for tip, pip in zip(self.FINGER_TIPS, self.FINGER_PIPS)
        )

        # A horizontal distance is used as a simple first approximation.
        # It works best when the palm faces the camera.
        thumb_open = abs(points[4].x - points[2].x) >= self.thumb_min_distance

        return four_fingers_open and thumb_open
