"""Camera setup and frame preparation."""
import cv2


def open_camera(camera_config: dict):
    camera = cv2.VideoCapture(camera_config["index"])
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, camera_config["width"])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_config["height"])
    if not camera.isOpened():
        camera.release()
        return None
    return camera


def prepare_frame(frame):
    """Mirror the camera image and convert it to MediaPipe's RGB format."""
    mirrored = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(mirrored, cv2.COLOR_BGR2RGB)
    return mirrored, rgb
