# '''referee_mode.py

# Referee Mode
# =============
# This script runs a camera positioned on the bowler's side and uses MediaPipe Pose to provide umpire decisions such as **Wide** detection. The implementation now includes colour‑based ball detection and a height check against the batsman's head, giving a realistic wide‑ball decision.

# Features
# --------
# - Real‑time pose detection using MediaPipe.
# - Colour‑based ball detection (HSV thresholding for a white cricket ball).
# - Visual overlay showing key landmarks (front foot, wrist, ball centre).
# - Wide detection based on:
#   * Horizontal position (front‑foot X‑coordinate beyond the crease line).
#   * Vertical position (ball higher than the batsman's head by a configurable margin).
# - Simple console output for decisions.

# Usage
# -----
# Run the script from the project root::
#     python referee_mode.py

# Press **q** or **Esc** to quit.
# '''

import os
import cv2
import mediapipe as mp
import numpy as np

# ------------------------------------------------------------
# Configuration – adjust thresholds to match your camera setup.
# ------------------------------------------------------------
# Set to a file path string (e.g. 'my_video.mp4') to read a video file, or None to use the webcam.
VIDEO_PATH ='bilal_bowling_action.mp4'

CREASE_X = 0.5  # Normalised X of crease line (0‑1 range).
WIDE_MARGIN = 0.07  # Horizontal margin beyond crease to be a wide.
WRIST_VEL_THRESH = 0.02  # Minimum wrist velocity to flag a delivery.
BALL_HSV_LOW = (0, 0, 200)  # HSV low bound for a white ball.
BALL_HSV_HIGH = (180, 30, 255)  # HSV high bound for a white ball.
HEIGHT_MARGIN = 0.05  # Ball must be this much higher (normalised) than head.

# ------------------------------------------------------------
# Helper: simple colour‑based ball detection.
# ------------------------------------------------------------
def detect_ball(frame):
    """Detect a white cricket ball using HSV thresholding.
    Returns normalised (x, y) in [0,1] or None if not found."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, BALL_HSV_LOW, BALL_HSV_HIGH)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    ((x, y), radius) = cv2.minEnclosingCircle(c)
    if radius < 3:
        return None
    h, w, _ = frame.shape
    return x / w, y / h

# ------------------------------------------------------------
# MediaPipe setup.
# ------------------------------------------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

# ------------------------------------------------------------
# Video capture.
# ------------------------------------------------------------

video_source = VIDEO_PATH if VIDEO_PATH is not None else 0
if VIDEO_PATH is not None:
    # If the relative path doesn't exist from the current working directory,
    # try to resolve it relative to the script's own folder.
    if not os.path.exists(video_source):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        alt_path = os.path.join(script_dir, VIDEO_PATH)
        if os.path.exists(alt_path):
            video_source = alt_path

cap = cv2.VideoCapture(video_source)
if not cap.isOpened():
    source_name = f"video file '{VIDEO_PATH}'" if VIDEO_PATH is not None else "camera"
    print(f"❌ Unable to open {source_name}")
    exit(1)

# Determine the appropriate frame delay for playback pacing
delay = 1
if VIDEO_PATH is not None:
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps > 0:
        delay = max(1, int(1000 / fps))

prev_wrist = None
wide_flag = False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        # Front foot – left foot (landmark 27) for a right‑handed bowler.
        front_ankle = lm[27]
        front_x = front_ankle.x
        # Wrist – right wrist (landmark 16) as proxy for ball release.
        wrist = lm[16]
        wrist_x = wrist.x
        # Head – nose (landmark 0) for vertical reference.
        head_y = lm[0].y
        # Draw pose skeleton.
        mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        # Visual cues for front foot and wrist.
        cv2.circle(frame, (int(front_x * w), int(front_ankle.y * h)), 8, (255, 0, 0), -1)
        cv2.circle(frame, (int(wrist_x * w), int(wrist.y * h)), 8, (0, 255, 0), -1)
        # --------------------------------------------------------
        # Ball detection and wide decision.
        # --------------------------------------------------------
        ball_pos = detect_ball(frame)
        is_wide = False
        if ball_pos:
            ball_x, ball_y = ball_pos
            # Draw ball centre.
            cv2.circle(frame, (int(ball_x * w), int(ball_y * h)), 8, (0, 165, 255), -1)
            # Horizontal condition (beyond crease).
            horiz = ball_x > CREASE_X + WIDE_MARGIN
            # Vertical condition (ball higher than head).
            vert = ball_y < head_y - HEIGHT_MARGIN
            if horiz and vert:
                is_wide = True
                cv2.putText(frame, 'Wide!', (30, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 0, 255), 3)
        # --------------------------------------------------------
        # Wrist velocity – detect a delivery.
        # --------------------------------------------------------
        if prev_wrist is not None:
            vel = np.linalg.norm([wrist_x - prev_wrist[0], wrist.y - prev_wrist[1]])
            if vel > WRIST_VEL_THRESH:
                decision = 'Wide' if is_wide else 'Legal'
                print(f'Delivery: {decision}')
                wide_flag = False
        prev_wrist = (wrist_x, wrist.y)

    cv2.imshow('Referee Mode - Bowler Side', frame)
    key = cv2.waitKey(delay) & 0xFF
    if key in (27, ord('q')):
        break

cap.release()
cv2.destroyAllWindows()
