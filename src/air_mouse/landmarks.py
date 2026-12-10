"""Hand landmark indices and geometry helpers.

All geometry helpers work on *pixel* coordinates.  Distances are normalised by
the hand size, which keeps every threshold independent of camera resolution and
of how close the user's hand is to the lens.
"""

from __future__ import annotations

import numpy as np

# MediaPipe Hands landmark indices (21 points per hand).
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# Skeleton edges used by the preview overlay.  The legacy
# ``mediapipe.solutions.drawing_utils`` helper no longer exists in the Tasks
# API, so we draw the connections ourselves.
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

# Finger joints used for the extended/folded heuristic.
_FINGERS = (
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
)


def to_pixel(landmarks: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convert normalised ``(21, 3)`` landmarks into ``(21, 2)`` pixels."""
    points = np.asarray(landmarks, dtype=np.float64)[:, :2].copy()
    points[:, 0] *= float(width)
    points[:, 1] *= float(height)
    return points


def distance(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 2D/3D points."""
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def hand_scale(landmarks_px: np.ndarray) -> float:
    """Reference length of the hand: wrist to middle-finger MCP.

    The value is small enough to stay inside a typical frame and large enough
    to stay stable, which makes it a good normaliser for gesture thresholds.
    """
    return max(distance(landmarks_px[WRIST], landmarks_px[MIDDLE_MCP]), 1e-6)


def pinch_ratio(landmarks_px: np.ndarray) -> float:
    """Thumb-tip to index-tip distance divided by the hand scale.

    A value near 0 means the fingers touch; ~1+ means the pinch is open.
    """
    return distance(landmarks_px[THUMB_TIP], landmarks_px[INDEX_TIP]) / hand_scale(landmarks_px)


def is_finger_extended(
    landmarks_px: np.ndarray,
    tip: int,
    pip: int,
    tolerance: float = 0.08,
) -> bool:
    """Heuristic: a finger is extended when its tip is farther from the wrist
    than its PIP joint by a small margin (the margin avoids flicker)."""
    wrist = landmarks_px[WRIST]
    tip_dist = distance(landmarks_px[tip], wrist)
    pip_dist = distance(landmarks_px[pip], wrist)
    return tip_dist > pip_dist * (1.0 + tolerance)


def finger_states(landmarks_px: np.ndarray) -> dict[str, bool]:
    """Extended/folded state for the four non-thumb fingers."""
    return {
        name: is_finger_extended(landmarks_px, tip, pip)
        for name, (tip, pip) in zip(
            ("index", "middle", "ring", "pinky"), _FINGERS, strict=True
        )
    }


def is_open_palm(landmarks_px: np.ndarray) -> bool:
    """True when all four long fingers are extended (pause gesture)."""
    return all(finger_states(landmarks_px).values())


def is_pointing(landmarks_px: np.ndarray) -> bool:
    """True for the standard "point" pose: index up, other three folded."""
    states = finger_states(landmarks_px)
    return states["index"] and not (states["middle"] or states["ring"] or states["pinky"])
