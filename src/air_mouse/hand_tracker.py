"""MediaPipe Tasks hand tracking wrapper.

MediaPipe 0.10.31+ removed the legacy ``mp.solutions`` API, so this module uses
the supported Tasks API (``HandLandmarker``).  Inference is fully on-device; the
only network use is the one-time model download performed by
``scripts/download_models.py``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

DEFAULT_MODEL_FILENAME = "hand_landmarker.task"


@dataclass(frozen=True)
class HandObservation:
    """One detected hand in normalised image coordinates."""

    landmarks: np.ndarray  # shape (21, 3), x/y/z in [0, 1] (z relative depth)
    world_landmarks: np.ndarray | None  # shape (21, 3), metres
    handedness: str
    score: float


class HandTracker:
    """Synchronous wrapper around ``HandLandmarker`` in VIDEO mode.

    VIDEO mode is used instead of LIVE_STREAM because the app already runs a
    deterministic frame loop; this keeps timestamps and results in lock-step
    with the frame being processed and avoids callback threading.
    """

    def __init__(
        self,
        model_path: str | Path,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Hand landmark model not found at {model_path}. "
                "Run: python scripts/download_models.py"
            )
        if num_hands < 1:
            raise ValueError("num_hands must be >= 1")

        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=int(num_hands),
            min_hand_detection_confidence=float(min_detection_confidence),
            min_hand_presence_confidence=float(min_detection_confidence),
            min_tracking_confidence=float(min_tracking_confidence),
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_timestamp_ms = -1
        logger.info("HandLandmarker loaded from %s", model_path)

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> list[HandObservation]:
        """Detect hands in a BGR frame.

        ``timestamp_ms`` is optional; a monotonic clock is used by default.  The
        Tasks API requires strictly increasing timestamps in VIDEO mode, which
        :meth:`_next_timestamp` guarantees even if the clock stalls.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, self._next_timestamp(timestamp_ms))

        observations: list[HandObservation] = []
        for index, landmarks in enumerate(result.hand_landmarks):
            points = np.array(
                [(point.x, point.y, point.z) for point in landmarks],
                dtype=np.float32,
            )

            world: np.ndarray | None = None
            if index < len(result.hand_world_landmarks):
                world = np.array(
                    [(p.x, p.y, p.z) for p in result.hand_world_landmarks[index]],
                    dtype=np.float32,
                )

            handedness = "unknown"
            score = 0.0
            if index < len(result.handedness) and result.handedness[index]:
                category = result.handedness[index][0]
                handedness = category.category_name or "unknown"
                score = float(category.score)

            observations.append(HandObservation(points, world, handedness, score))

        return observations

    def _next_timestamp(self, timestamp_ms: int | None) -> int:
        stamp = int(timestamp_ms) if timestamp_ms is not None else int(time.monotonic() * 1000)
        if stamp <= self._last_timestamp_ms:
            stamp = self._last_timestamp_ms + 1
        self._last_timestamp_ms = stamp
        return stamp

    def close(self) -> None:
        self._landmarker.close()
        logger.info("HandLandmarker closed")

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
