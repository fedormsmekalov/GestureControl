import math


class VSignGesture:
    """Detect a stable V/peace sign: index and middle extended, ring and pinky folded."""

    WRIST = 0
    FINGER_TIPS = (8, 12, 16, 20)
    FINGER_PIPS = (6, 10, 14, 18)

    EXTENDED_RATIO = 1.15
    FOLDED_RATIO = 1.10
    STABLE_FRAMES = 3

    def __init__(self):
        self.reset()

    @staticmethod
    def _distance(a, b) -> float:
        return math.sqrt(
            (a.x - b.x) ** 2
            + (a.y - b.y) ** 2
            + (a.z - b.z) ** 2
        )

    def reset(self) -> None:
        self.stable_frames = 0
        self.was_triggered = False

    def detect(self, hand_landmarks) -> bool:
        points = hand_landmarks.landmark
        wrist = points[self.WRIST]

        extended = []
        folded = []
        for tip_index, pip_index in zip(self.FINGER_TIPS, self.FINGER_PIPS):
            tip_distance = self._distance(points[tip_index], wrist)
            pip_distance = self._distance(points[pip_index], wrist)
            if pip_distance <= 1e-6:
                self.reset()
                return False
            extended.append(tip_distance >= pip_distance * self.EXTENDED_RATIO)
            folded.append(tip_distance <= pip_distance * self.FOLDED_RATIO)

        is_v_sign = (
            extended[0]
            and extended[1]
            and folded[2]
            and folded[3]
        )

        if not is_v_sign:
            self.reset()
            return False

        self.stable_frames += 1
        if self.stable_frames >= self.STABLE_FRAMES and not self.was_triggered:
            self.was_triggered = True
            return True

        return False
