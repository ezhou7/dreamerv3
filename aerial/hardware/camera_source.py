"""Grab frames from a V4L2 camera with OpenCV.

Default: the Arducam USB camera on this Orange Pi 5, by its stable
/dev/v4l/by-id name. Its /dev/videoN number changes when it reconnects
(it moved from video20 to video21 once already). Keeps only the newest
frame, as RGB uint8, so a slow consumer never sees old frames.
"""
import os
import re

from aerial.hardware.sources import Reader

DEFAULT_DEVICE = ("/dev/v4l/by-id/"
                  "usb-Arducam_Technology_Co.__Ltd._USB_Camera_SN0001-video-index0")


def _v4l2_index(device):
    """'/dev/v4l/by-id/...' or '/dev/video21' or '21' -> 21."""
    if str(device).isdigit():
        return int(device)
    real = os.path.realpath(device)
    m = re.fullmatch(r"/dev/video(\d+)", real)
    if not m:
        raise RuntimeError(f"{device} is not a /dev/videoN device ({real})")
    return int(m.group(1))


class CameraReader(Reader):
    """Fields in latest(): frame (H, W, 3) uint8 RGB at capture size."""

    name = "camera"

    def __init__(self, device=DEFAULT_DEVICE, width=640, height=480, fps=30):
        super().__init__()
        self.device = device
        self.width, self.height, self.fps = int(width), int(height), int(fps)
        self._cap = None

    def _open(self):
        import cv2
        # Re-resolve on every (re)connect: the number may have changed.
        cap = cv2.VideoCapture(_v4l2_index(self.device), cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.device}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        # No CAP_PROP_BUFFERSIZE=1: with the Arducam it drops MJPG to
        # 0-15 fps. This thread reads every frame anyway, so the newest
        # frame is never more than one frame old.
        self._cap = cap
        self._fails = 0

    def _close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def _poll(self):
        import cv2
        ok, bgr = self._cap.read()
        if not ok:
            self._fails += 1
            if self._fails > 30:          # ~1 s of failures: reconnect
                raise RuntimeError("camera read failed")
            return
        self._fails = 0
        self._update(frame=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
