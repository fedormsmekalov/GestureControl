import math


class FingerSnapGesture:
    """Detect a finger snap from the middle-finger movement sequence."""

    THUMB_TIP = 4
    MIDDLE_TIP = 12
    RING_TIP = 16
    WRIST = 0
    MIDDLE_MCP = 9

    def __init__(
        self,
        preparation_thumb_ratio: float = 0.38,
        preparation_ring_ratio: float = 0.55,
        folded_ring_ratio: float = 1.45,
        thumb_separation_ratio: float = 0.10,
        ring_approach_ratio: float = 0.15,
        min_thumb_change_ratio: float = 0.12,
        min_ring_change_ratio: float = 0.16,
        max_preparation_frames: int = 12,
        cooldown_frames: int = 8,
    ):
        self.preparation_thumb_ratio = preparation_thumb_ratio
        self.preparation_ring_ratio = preparation_ring_ratio
        self.folded_ring_ratio = folded_ring_ratio
        self.thumb_separation_ratio = thumb_separation_ratio
        self.ring_approach_ratio = ring_approach_ratio
        self.min_thumb_change_ratio = min_thumb_change_ratio
        self.min_ring_change_ratio = min_ring_change_ratio
        self.max_preparation_frames = max_preparation_frames
        self.cooldown_frames = cooldown_frames
        self.reset()

    @staticmethod
    def _distance(a, b) -> float:
        return math.sqrt(
            (a.x - b.x) ** 2
            + (a.y - b.y) ** 2
            + (a.z - b.z) ** 2
        )

    def reset(self) -> None:
        self.prepared = False
        self.preparation_age = 0
        self.start_thumb_distance = 0.0
        self.start_ring_distance = 0.0
        self.previous_thumb_distance = None
        self.previous_ring_distance = None
        self.cooldown = 0

    def detect(self, hand_landmarks) -> bool:
        points = hand_landmarks.landmark
        scale = self._distance(points[self.WRIST], points[self.MIDDLE_MCP])
        if scale <= 1e-6:
            self.reset()
            return False

        thumb_distance = self._distance(
            points[self.THUMB_TIP], points[self.MIDDLE_TIP]
        )
        ring_distance = self._distance(
            points[self.MIDDLE_TIP], points[self.RING_TIP]
        )
        ring_to_wrist = self._distance(
            points[self.RING_TIP], points[self.WRIST]
        )

        # The ring fingertip must remain curled close to the palm root
        # throughout both the preparation and the snap movement.
        if ring_to_wrist > self.folded_ring_ratio * scale:
            self.prepared = False
            self.preparation_age = 0
            self.previous_thumb_distance = thumb_distance
            self.previous_ring_distance = ring_distance
            if self.cooldown:
                self.cooldown -= 1
            return False

        if self.cooldown:
            self.cooldown -= 1
            self.previous_thumb_distance = thumb_distance
            self.previous_ring_distance = ring_distance
            return False

        if not self.prepared:
            if (
                thumb_distance <= self.preparation_thumb_ratio * scale
                and ring_distance >= self.preparation_ring_ratio * scale
            ):
                self.prepared = True
                self.preparation_age = 0
                self.start_thumb_distance = thumb_distance
                self.start_ring_distance = ring_distance

            self.previous_thumb_distance = thumb_distance
            self.previous_ring_distance = ring_distance
            return False

        self.preparation_age += 1
        previous_thumb = self.previous_thumb_distance
        previous_ring = self.previous_ring_distance
        self.previous_thumb_distance = thumb_distance
        self.previous_ring_distance = ring_distance

        if self.preparation_age > self.max_preparation_frames:
            self.prepared = False
            return False

        if previous_thumb is None or previous_ring is None:
            return False

        thumb_increased = thumb_distance - self.start_thumb_distance
        ring_decreased = self.start_ring_distance - ring_distance
        fast_thumb_change = thumb_distance - previous_thumb
        fast_ring_change = previous_ring - ring_distance

        snapped = (
            thumb_increased >= self.thumb_separation_ratio * scale
            and ring_decreased >= self.ring_approach_ratio * scale
            and fast_thumb_change >= self.min_thumb_change_ratio * scale
            and fast_ring_change >= self.min_ring_change_ratio * scale
        )

        if snapped:
            self.prepared = False
            self.preparation_age = 0
            self.cooldown = self.cooldown_frames
            return True

        # If the fingers return to the initial pose without a quick snap,
        # cancel this preparation and wait for a fresh attempt.
        if (
            thumb_distance > self.preparation_thumb_ratio * scale * 1.8
            and ring_distance > self.start_ring_distance
        ):
            self.prepared = False
            self.preparation_age = 0

        return False
