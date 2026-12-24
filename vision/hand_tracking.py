"""MediaPipe hand-tracking setup."""
import mediapipe as mp


def create_hand_tracker(detection_config: dict):
    hands_module = mp.solutions.hands
    drawing_utils = mp.solutions.drawing_utils
    tracker = hands_module.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=detection_config["model_complexity"],
        min_detection_confidence=detection_config["min_detection_confidence"],
        min_tracking_confidence=detection_config["min_tracking_confidence"],
    )
    return hands_module, drawing_utils, tracker
