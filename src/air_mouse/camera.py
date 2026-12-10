"""Camera access.

``FrameSource`` is intentionally tiny so other sources (for example an
Android/iOS phone streaming MJPEG over the LAN) can be added later without
touching the rest of the application.  ``OpenCVCameraSource`` already accepts a
URL, which covers most IP-camera apps.
"""

from __future__ import annotations

import logging
import sys
from typing import Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class FrameSource(Protocol):
    """Minimal interface consumed by the application loop."""

    @property
    def is_open(self) -> bool: ...

    def read(self) -> np.ndarray | None: ...

    def release(self) -> None: ...


class OpenCVCameraSource:
    """Webcam or network stream backed by ``cv2.VideoCapture``."""

    def __init__(
        self,
        source: int | str,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
    ) -> None:
        if isinstance(source, str) and not source.strip():
            raise ValueError("Camera source string must not be empty")
        self._source = source
        self._width = width
        self._height = height
        self._fps = fps
        self._capture: cv2.VideoCapture | None = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def open(self) -> None:
        if self.is_open:
            return

        # DirectShow opens much faster on Windows and avoids the MSMF delay.
        # It only applies to local indexes; URLs need the default backend.
        use_dshow = sys.platform == "win32" and isinstance(self._source, int)
        backend = cv2.CAP_DSHOW if use_dshow else cv2.CAP_ANY

        capture = cv2.VideoCapture(self._source, backend)
        if not capture.isOpened() and use_dshow:
            logger.debug("DirectShow failed for source %r; retrying with default backend", self._source)
            capture.release()
            capture = cv2.VideoCapture(self._source, cv2.CAP_ANY)

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(
                f"Could not open camera source {self._source!r}. "
                "Close other apps using the camera or pass a different --camera index/URL."
            )

        if self._width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        if self._height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        if self._fps:
            capture.set(cv2.CAP_PROP_FPS, self._fps)
        # Keep only the newest frame queued: lower latency, fewer stale frames.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        actual_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        actual_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        actual_fps = capture.get(cv2.CAP_PROP_FPS) or 0.0

        self._capture = capture
        logger.info(
            "Camera opened: source=%r, %dx%d @ %.1f fps",
            self._source, actual_w, actual_h, actual_fps,
        )

    def read(self) -> np.ndarray | None:
        if not self.is_open:
            return None
        ok, frame = self._capture.read()  # type: ignore[union-attr]
        if not ok or frame is None or frame.size == 0:
            logger.debug("Camera returned an empty frame")
            return None
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
            logger.info("Camera released")

    def __enter__(self) -> "OpenCVCameraSource":
        self.open()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.release()
