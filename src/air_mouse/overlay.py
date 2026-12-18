"""On-screen debug overlay drawn with OpenCV primitives."""

from __future__ import annotations

import cv2
import numpy as np

from . import landmarks as lm

_LANDMARK_COLOR = (0, 255, 0)
_CONNECTION_COLOR = (0, 200, 0)
_HUD_COLOR = (255, 255, 255)
_HUD_BG = (0, 0, 0)
_ACTIVE_COLOR = (200, 200, 0)
_PAUSE_COLOR = (0, 0, 255)
_CLICK_COLOR = (0, 255, 0)
_PINCH_COLOR = (0, 0, 255)
_OPEN_COLOR = (0, 255, 255)


def draw_landmarks(frame: np.ndarray, landmarks_px: np.ndarray) -> None:
    height, width = frame.shape[:2]
    for start, end in lm.HAND_CONNECTIONS:
        p1 = (int(landmarks_px[start][0]), int(landmarks_px[start][1]))
        p2 = (int(landmarks_px[end][0]), int(landmarks_px[end][1]))
        cv2.line(frame, p1, p2, _CONNECTION_COLOR, 2, cv2.LINE_AA)
    for x, y in landmarks_px:
        center = (int(x), int(y))
        if 0 <= center[0] < width and 0 <= center[1] < height:
            cv2.circle(frame, center, 3, _LANDMARK_COLOR, -1, cv2.LINE_AA)


def draw_fingertip(frame: np.ndarray, landmarks_px: np.ndarray, index: int = lm.INDEX_TIP) -> None:
    height, width = frame.shape[:2]
    center = (int(landmarks_px[index][0]), int(landmarks_px[index][1]))
    if 0 <= center[0] < width and 0 <= center[1] < height:
        cv2.circle(frame, center, 10, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, center, 3, (0, 255, 255), -1, cv2.LINE_AA)


def draw_pinch(frame: np.ndarray, landmarks_px: np.ndarray, pinched: bool) -> None:
    """Highlight the thumb and index tips plus the gap between them."""
    height, width = frame.shape[:2]
    thumb = (int(landmarks_px[lm.THUMB_TIP][0]), int(landmarks_px[lm.THUMB_TIP][1]))
    index = (int(landmarks_px[lm.INDEX_TIP][0]), int(landmarks_px[lm.INDEX_TIP][1]))
    color = _PINCH_COLOR if pinched else _OPEN_COLOR
    for center in (thumb, index):
        if 0 <= center[0] < width and 0 <= center[1] < height:
            cv2.circle(frame, center, 9, color, 2, cv2.LINE_AA)
    cv2.line(frame, thumb, index, color, 2, cv2.LINE_AA)


def draw_active_area(frame: np.ndarray, margin: float) -> None:
    """Show the region of the frame that maps onto the whole screen."""
    height, width = frame.shape[:2]
    x1 = int(margin * width)
    y1 = int(margin * height)
    x2 = int((1.0 - margin) * width)
    y2 = int((1.0 - margin) * height)
    cv2.rectangle(frame, (x1, y1), (x2, y2), _ACTIVE_COLOR, 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    *,
    fps: float,
    hands: int,
    paused: bool,
    cursor_xy: tuple[int, int] | None = None,
    status: str | None = None,
    pinched: bool = False,
    pinch_ratio: float | None = None,
    action: str = "none",
    clicks_enabled: bool = True,
    phase: str = "idle",
    pending_left_click: bool = False,
    double_pinch_remaining_s: float | None = None,
) -> None:
    height = frame.shape[0]
    lines = [
        "AI Air Mouse - single/double pinch",
        f"FPS: {fps:5.1f}",
        f"Hands: {hands}",
        f"Status: {status or ('PAUSED' if paused else 'ACTIVE')}",
    ]
    if cursor_xy is not None:
        lines.append(f"Cursor: {cursor_xy[0]}, {cursor_xy[1]}")
    else:
        lines.append("Cursor: --")
    if pinch_ratio is None:
        lines.append("Pinch: --")
    else:
        pinch_label = "PINCH DETECTED" if pinched else "OPEN"
        lines.append(f"Pinch: {pinch_label} ({pinch_ratio:.2f})")
    if pending_left_click:
        remaining_ms = int(round((double_pinch_remaining_s or 0.0) * 1000))
        lines.append(f"Gesture: WAITING FOR SECOND PINCH ({remaining_ms} ms)")
    elif phase == "first_pinch":
        lines.append("Gesture: PINCH DETECTED (1st)")
    elif phase == "second_pinch":
        lines.append("Gesture: SECOND PINCH")
    else:
        lines.append(f"Gesture: {phase.upper()}")
    if action == "left_click":
        lines.append("Action: LEFT CLICK")
    elif action == "right_click":
        lines.append("Action: RIGHT CLICK")
    else:
        lines.append(f"Click: {'enabled' if clicks_enabled else 'disabled'}")
    lines.append("Keys: Q/Esc quit  P pause  C clicks  R reset")

    line_height = 24
    box_height = line_height * len(lines) + 10
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, height - box_height - 8), (520, height - 8), _HUD_BG, -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    color = _HUD_COLOR
    if paused:
        color = _PAUSE_COLOR
    elif status == "NO HAND":
        color = _PAUSE_COLOR
    elif action in ("left_click", "right_click"):
        color = _CLICK_COLOR
    elif pending_left_click:
        color = _OPEN_COLOR

    for index, text in enumerate(lines):
        y = height - box_height + 20 + index * line_height
        cv2.putText(
            frame, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
        )
