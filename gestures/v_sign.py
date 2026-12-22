import math


class VSignGesture:
    """Detect a stable open hand with all five fingers fully extended."""

    WRIST = 0
    STABLE_FRAMES = 3
    EXTENDED_RATIO = 1.10
    STRAIGHT_COSINE_MAX = -0.75

    # (base, bend joint, tip) for index, middle, ring and pinky.
    FINGERS = (
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20),
    )

    def __init__(self):
        self.reset()

    @staticmethod
    def _distance(a, b) -> float:
        return math.sqrt(
            (a.x - b.x) ** 2
            + (a.y - b.y) ** 2
            + (a.z - b.z) ** 2
        )

    @staticmethod
    def _is_straight(base, joint, tip) -> bool:
        # At a straight finger joint, vectors from the joint toward
        # the base and toward the tip point in nearly opposite directions.
        ax = base.x - joint.x
        ay = base.y - joint.y
        az = base.z - joint.z
        bx = tip.x - joint.x
        by = tip.y - joint.y
        bz = tip.z - joint.z

        a_length = math.sqrt(ax * ax + ay * ay + az * az)
        b_length = math.sqrt(bx * bx + by * by + bz * bz)
        if a_length <= 1e-6 or b_length <= 1e-6:
            return False

        cosine = (ax * bx + ay * by + az * bz) / (a_length * b_length)
        return cosine <= VSignGesture.STRAIGHT_COSINE_MAX

    def reset(self) -> None:
        self.stable_frames = 0
        self.was_triggered = False

    def detect(self, hand_landmarks) -> bool:
        points = hand_landmarks.landmark
        wrist = points[self.WRIST]

        # All four fingers must be extended away from the wrist and straight.
        for base_index, joint_index, tip_index in self.FINGERS:
            base = points[base_index]
            joint = points[joint_index]
            tip = points[tip_index]

            if self._distance(tip, wrist) < self._distance(joint, wrist) * self.EXTENDED_RATIO:
                self.reset()
                return False
            if not self._is_straight(base, joint, tip):
                self.reset()
                return False

        # The thumb must also be straight and extended away from the palm.
        thumb_base = points[2]
        thumb_joint = points[3]
        thumb_tip = points[4]
        if self._distance(thumb_tip, wrist) < self._distance(thumb_joint, wrist) * self.EXTENDED_RATIO:
            self.reset()
            return False
        if not self._is_straight(thumb_base, thumb_joint, thumb_tip):
            self.reset()
            return False

        self.stable_frames += 1
        if self.stable_frames >= self.STABLE_FRAMES and not self.was_triggered:
            self.was_triggered = True
            return True

        return False
