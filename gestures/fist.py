import math


class FistGesture:
    """Detect stable fist/open-hand transitions with hysteresis."""

    FIST_FRAMES = 7
    OPEN_FRAMES = 5
    FINGER_CURL_RATIO = 0.82
    THUMB_FOLD_RATIO = 0.95

    FINGERS = ((6, 8), (10, 12), (14, 16), (18, 20))

    @staticmethod
    def _distance(a, b):
        return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)

    def __init__(self):
        self.reset()

    def reset(self):
        self.closed = False
        self.fist_frames = 0
        self.open_frames = 0

    def update(self, hand_landmarks):
        """Return 'closed', 'opened', or None when a stable transition occurs."""
        p = hand_landmarks.landmark
        wrist = p[0]
        curled = 0
        for pip_index, tip_index in self.FINGERS:
            if self._distance(p[tip_index], wrist) < self._distance(p[pip_index], wrist) * self.FINGER_CURL_RATIO:
                curled += 1

        # The thumb should be folded across the palm, not merely outside the frame.
        thumb_folded = self._distance(p[4], p[5]) < self._distance(p[2], p[5]) * self.THUMB_FOLD_RATIO
        is_fist = curled >= 4 and thumb_folded

        if is_fist:
            self.open_frames = 0
            self.fist_frames += 1
            if not self.closed and self.fist_frames >= self.FIST_FRAMES:
                self.closed = True
                self.fist_frames = 0
                return "closed"
        else:
            self.fist_frames = 0
            self.open_frames += 1
            if self.closed and self.open_frames >= self.OPEN_FRAMES:
                self.closed = False
                self.open_frames = 0
                return "opened"
        return None
