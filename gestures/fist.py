import math

from gestures.base import Gesture


class FistGesture(Gesture):
    """Detect a closed fist by checking whether fingertips curl toward the palm."""

    FINGER_TIPS = (8, 12, 16, 20)
    FINGER_PIPS = (6, 10, 14, 18)

    def __init__(self, curl_ratio: float = 0.88):
        self.curl_ratio = curl_ratio

    @staticmethod
    def _distance(a, b) -> float:
        return math.hypot(a.x - b.x, a.y - b.y)

    def detect(self, hand_landmarks) -> bool:
        points = hand_landmarks.landmark
        palm_center = points[0]

        curled_fingers = 0
        for tip_index, pip_index in zip(self.FINGER_TIPS, self.FINGER_PIPS):
            tip_distance = self._distance(points[tip_index], palm_center)
            pip_distance = self._distance(points[pip_index], palm_center)

            if tip_distance < pip_distance * self.curl_ratio:
                curled_fingers += 1

        return curled_fingers >= 3

    @staticmethod
    def get_position(hand_landmarks) -> tuple[float, float]:
        """Return the normalized center of the palm (x, y)."""
        points = hand_landmarks.landmark
        palm_indices = (0, 5, 9, 13, 17)
        x = sum(points[index].x for index in palm_indices) / len(palm_indices)
        y = sum(points[index].y for index in palm_indices) / len(palm_indices)
        return x, y
