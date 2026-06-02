import cv2
import numpy as np

def detect_ball(frame):
    """
    Detects a cricket ball (red/orange) in the given BGR frame.

    Returns:
        (cx, cy): pixel centre of the ball if confidently detected.
        (None, None): if no ball found.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Wider HSV range to capture red cricket balls under varied lighting.
    # Cricket balls are red; in HSV red wraps around 0/180.
    lower1 = np.array([0,   100, 100])
    upper1 = np.array([10,  255, 255])
    lower2 = np.array([160, 100, 100])
    upper2 = np.array([180, 255, 255])

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask  = cv2.bitwise_or(mask1, mask2)

    # Morphological clean-up: remove noise specks, fill small holes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, None

    # Pick the largest contour
    c = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(c)

    # Minimum area threshold — raised to reduce false positives
    if area < 300:
        return None, None

    # Circularity check: 4π·A / P² — should be close to 1.0 for a circle
    perimeter = cv2.arcLength(c, True)
    if perimeter == 0:
        return None, None
    circularity = (4 * np.pi * area) / (perimeter ** 2)
    if circularity < 0.4:
        return None, None

    x, y, w, h = cv2.boundingRect(c)
    cx = x + w // 2
    cy = y + h // 2

    # Draw on frame for visual feedback
    cv2.circle(frame, (cx, cy), max(w, h) // 2, (0, 165, 255), 2)
    cv2.circle(frame, (cx, cy), 3, (0, 165, 255), -1)

    return cx, cy