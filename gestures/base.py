from abc import ABC, abstractmethod


class Gesture(ABC):
    """Base interface for gesture detectors."""

    @abstractmethod
    def detect(self, hand_landmarks) -> bool:
        """Return True when the gesture is detected."""
        raise NotImplementedError
