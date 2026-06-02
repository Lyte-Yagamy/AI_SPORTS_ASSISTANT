"""
Bowling Unified Analyzer
=========================
A unified cricket analysis tool merging:
  1. Bowler Action Live Scorer (MediaPipe Pose skeleton + ML scoring)
  2. Ball Trajectory Tracker (HSV red-ball detection + Physics-based scorecard)

Features:
  - Hardcoded video path input inside the code (editable in __main__).
  - SPACE key trigger to record a 60-frame delivery for Pose ML scoring.
  - Frame-by-frame red-ball detection (blue circle + red bounding box) drawn on the live feed.
  - Separate terminal outputs for Bowler Action (pose score) and Ball Trajectory (scorecard).
  - Trajectory 3D tube, spheres, and scorecard overlay drawn ONLY on the saved 'tracked_bowl_image.png'.
  - Saves the processed video to '[video_base]_with_bounding_boxes.mp4'.
"""

import cv2
import mediapipe as mp
import numpy as np
import joblib
import time
import math
import os
import sys
import re
from scipy.interpolate import CubicSpline

# ═════════════════════════════════════════════════════════════════════════════
# CONFIGURATION & PATHS
# ═════════════════════════════════════════════════════════════════════════════

SCRIPT_DIR        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR        = os.path.join(SCRIPT_DIR, "..", "models")
MODEL_PATH        = os.path.join(MODELS_DIR, "bowling_scorer.joblib")
FEATURE_COLS_PATH = os.path.join(MODELS_DIR, "feature_cols.txt")
DEFAULT_FRAMES    = 60          # frames per delivery for pose model
SCORE_HISTORY_LEN = 5           # rolling average window

# ═════════════════════════════════════════════════════════════════════════════
# BALL DETECTION PARAMETERS — tuned for a RED CRICKET BALL
# ═════════════════════════════════════════════════════════════════════════════

# HSV ranges: high-saturation reds only
LOWER_RED1 = np.array([0, 150, 70])
UPPER_RED1 = np.array([8, 255, 255])
LOWER_RED2 = np.array([165, 150, 70])
UPPER_RED2 = np.array([180, 255, 255])

# Morphological kernel for cleaning the mask
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Blob geometry thresholds
MIN_CIRCULARITY = 0.55
MIN_AREA        = 40
MAX_AREA        = 5000
MIN_RADIUS      = 3
MAX_RADIUS      = 45

# Temporal consistency — max pixel jump between consecutive detections
MAX_JUMP_PX = 250

# ═════════════════════════════════════════════════════════════════════════════
# MEDIAPIPE LANDMARK INDICES (BlazePose 33-point model)
# ═════════════════════════════════════════════════════════════════════════════

MP_NOSE       = 0
MP_L_SHOULDER = 11
MP_R_SHOULDER = 12
MP_L_ELBOW    = 13
MP_R_ELBOW    = 14
MP_L_WRIST    = 15
MP_R_WRIST    = 16
MP_L_HIP      = 23
MP_R_HIP      = 24
MP_L_KNEE     = 25
MP_R_KNEE     = 26
MP_L_ANKLE    = 27
MP_R_ANKLE    = 28

# ═════════════════════════════════════════════════════════════════════════════
# GEOMETRY HELPERS (from bowling_live_scorer.py)
# ═════════════════════════════════════════════════════════════════════════════

def _lm(landmarks, idx, w=1, h=1):
    """Return (x, y, z) for a landmark, scaled to pixel coords."""
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h, lm.z * w])


def angle_3pts(a, b, c):
    """Angle at vertex b between vectors ba and bc (degrees)."""
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return math.degrees(math.acos(np.clip(cos_angle, -1.0, 1.0)))


def velocity(pt_curr, pt_prev, dt=1.0):
    """Euclidean speed (pixels/frame)."""
    return np.linalg.norm(pt_curr - pt_prev) / (dt + 1e-9)

# ═════════════════════════════════════════════════════════════════════════════
# POSE FEATURE EXTRACTION (from bowling_live_scorer.py)
# ═════════════════════════════════════════════════════════════════════════════

def extract_frame_features(landmarks, prev_landmarks, w, h):
    """Returns a dict matching the numeric FEATURE_COLS used at training time."""
    lm  = lambda idx: _lm(landmarks,      idx, w, h)
    plm = lambda idx: _lm(prev_landmarks, idx, w, h) if prev_landmarks else lm(idx)

    # Joint positions
    wrist_r    = lm(MP_R_WRIST)
    wrist_l    = lm(MP_L_WRIST)
    elbow_r    = lm(MP_R_ELBOW)
    elbow_l    = lm(MP_L_ELBOW)
    shoulder_r = lm(MP_R_SHOULDER)
    shoulder_l = lm(MP_L_SHOULDER)
    hip_r      = lm(MP_R_HIP)
    hip_l      = lm(MP_L_HIP)
    knee_r     = lm(MP_R_KNEE)
    knee_l     = lm(MP_L_KNEE)
    ankle_r    = lm(MP_R_ANKLE)
    ankle_l    = lm(MP_L_ANKLE)
    nose       = lm(MP_NOSE)

    # Velocities
    hip_vel      = (velocity(hip_r,     plm(MP_R_HIP))     + velocity(hip_l,     plm(MP_L_HIP)))     / 2
    wrist_vel    = velocity(wrist_r, plm(MP_R_WRIST))
    shoulder_vel = (velocity(shoulder_r, plm(MP_R_SHOULDER)) + velocity(shoulder_l, plm(MP_L_SHOULDER))) / 2
    ankle_vel    = (velocity(ankle_r, plm(MP_R_ANKLE))      + velocity(ankle_l, plm(MP_L_ANKLE)))      / 2

    # Angles
    bowl_elbow_angle    = angle_3pts(shoulder_r, elbow_r, wrist_r)
    wrist_cock_angle    = angle_3pts(elbow_r, wrist_r, wrist_l)
    shoulder_rot_angle  = angle_3pts(shoulder_l, shoulder_r, hip_r)
    trunk_lean_angle    = angle_3pts(shoulder_r, hip_r, ankle_r)
    front_knee_angle    = angle_3pts(hip_l, knee_l, ankle_l)
    back_knee_angle     = angle_3pts(hip_r, knee_r, ankle_r)
    stride_angle        = angle_3pts(hip_r, ankle_l, ankle_r)
    hip_drive_angle     = angle_3pts(knee_r, hip_r, shoulder_r)

    # Derived
    hip_shoulder_sep    = np.linalg.norm(hip_r - shoulder_r)
    head_alignment      = abs(nose[0] - (shoulder_r[0] + shoulder_l[0]) / 2)
    bowl_arm_height     = shoulder_r[1] - wrist_r[1]
    follow_through_ext  = np.linalg.norm(wrist_r - hip_r)
    com_x               = ((hip_r + hip_l) / 2)[0]
    com_y               = ((hip_r + hip_l) / 2)[1]
    hip_shoulder_sep_deg = angle_3pts(hip_r, hip_l, shoulder_r)
    arm_bowl_symmetry   = abs(np.linalg.norm(shoulder_r - wrist_r) -
                              np.linalg.norm(shoulder_l - wrist_l))
    balance_score_feat  = 1.0 / (1.0 + abs(com_x - w / 2) / w)

    return {
        "phase_label":         0,
        "hip_velocity":        hip_vel,
        "wrist_velocity":      wrist_vel,
        "shoulder_velocity":   shoulder_vel,
        "ankle_velocity":      ankle_vel,
        "bowl_elbow_angle":    bowl_elbow_angle,
        "wrist_cock_angle":    wrist_cock_angle,
        "shoulder_rot_angle":  shoulder_rot_angle,
        "trunk_lean_angle":    trunk_lean_angle,
        "front_knee_angle":    front_knee_angle,
        "back_knee_angle":     back_knee_angle,
        "hip_shoulder_sep":    hip_shoulder_sep,
        "stride_angle":        stride_angle,
        "head_alignment":      head_alignment,
        "bowl_arm_height":     bowl_arm_height,
        "follow_through_ext":  follow_through_ext,
        "hip_drive_angle":     hip_drive_angle,
        "wrist_x": wrist_r[0],     "wrist_y": wrist_r[1],     "wrist_z": wrist_r[2],
        "elbow_x": elbow_r[0],     "elbow_y": elbow_r[1],     "elbow_z": elbow_r[2],
        "rshoulder_x": shoulder_r[0], "rshoulder_y": shoulder_r[1], "rshoulder_z": shoulder_r[2],
        "lshoulder_x": shoulder_l[0], "lshoulder_y": shoulder_l[1], "lshoulder_z": shoulder_l[2],
        "rhip_x": hip_r[0],        "rhip_y": hip_r[1],        "rhip_z": hip_r[2],
        "lhip_x": hip_l[0],        "lhip_y": hip_l[1],        "lhip_z": hip_l[2],
        "rknee_x": knee_r[0],      "rknee_y": knee_r[1],      "rknee_z": knee_r[2],
        "lknee_x": knee_l[0],      "lknee_y": knee_l[1],      "lknee_z": knee_l[2],
        "rankle_x": ankle_r[0],    "rankle_y": ankle_r[1],    "rankle_z": ankle_r[2],
        "lankle_x": ankle_l[0],    "lankle_y": ankle_l[1],    "lankle_z": ankle_l[2],
        "centre_of_mass_x": com_x, "centre_of_mass_y": com_y,
        "hip_shoulder_sep_deg": hip_shoulder_sep_deg,
        "arm_bowl_symmetry":   arm_bowl_symmetry,
        "balance_score":       balance_score_feat,
    }


def aggregate_frames(frame_list, feature_cols):
    """Mirror the training aggregation: mean, std, min, max per feature."""
    import pandas as pd
    df = pd.DataFrame(frame_list)[feature_cols]
    row = {}
    for col in feature_cols:
        vals = df[col].values.astype(float)
        row[f"{col}_mean"] = vals.mean()
        row[f"{col}_std"]  = vals.std()
        row[f"{col}_min"]  = vals.min()
        row[f"{col}_max"]  = vals.max()
    return np.array(list(row.values()), dtype=np.float32).reshape(1, -1)

# ═════════════════════════════════════════════════════════════════════════════
# BALL DETECTION (from Ball_Tracker_1.py)
# ═════════════════════════════════════════════════════════════════════════════

def detect_ball_in_frame(frame, trajectory_points):
    """Detect the red cricket ball using HSV segmentation, cleanup, and contour logic."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask1 = cv2.inRange(hsv, LOWER_RED1, UPPER_RED1)
    mask2 = cv2.inRange(hsv, LOWER_RED2, UPPER_RED2)
    full_mask = cv2.add(mask1, mask2)

    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_OPEN, MORPH_KERNEL, iterations=2)
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, MORPH_KERNEL, iterations=2)

    full_mask = cv2.GaussianBlur(full_mask, (5, 5), 0)
    _, full_mask = cv2.threshold(full_mask, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detected_circles = []

    for c in contours:
        blob_area = cv2.contourArea(c)
        blob_perimeter = cv2.arcLength(c, True)

        if blob_perimeter == 0:
            continue

        blob_circularity = (4 * np.pi * blob_area) / (blob_perimeter ** 2)

        (x, y), radius = cv2.minEnclosingCircle(c)
        center = (int(x), int(y))
        radius_val = int(radius)

        if (blob_circularity >= MIN_CIRCULARITY
                and MIN_AREA <= blob_area <= MAX_AREA
                and MIN_RADIUS <= radius_val <= MAX_RADIUS):

            enclosing_area = np.pi * radius ** 2
            fill_ratio = blob_area / enclosing_area if enclosing_area > 0 else 0
            if fill_ratio >= 0.35:
                detected_circles.append([center, radius_val, blob_area, blob_circularity, fill_ratio])

    if len(detected_circles) == 0:
        return None, None

    if len(trajectory_points) >= 2:
        prev = np.array(trajectory_points[-1])
        prev2 = np.array(trajectory_points[-2])
        predicted = prev + (prev - prev2)

        def candidate_score(blob):
            dist = np.linalg.norm(np.array(blob[0]) - predicted)
            if dist > MAX_JUMP_PX:
                return -1
            return blob[3] * blob[4] / (1.0 + dist * 0.01)

        scored = [(candidate_score(b), b) for b in detected_circles]
        scored = [(s, b) for s, b in scored if s > 0]
        if scored:
            best = max(scored, key=lambda x: x[0])[1]
        else:
            best = None
    elif len(trajectory_points) == 1:
        prev = np.array(trajectory_points[-1])
        nearby = [b for b in detected_circles
                  if np.linalg.norm(np.array(b[0]) - prev) <= MAX_JUMP_PX]
        if nearby:
            best = max(nearby, key=lambda b: b[3] * b[4])
        else:
            best = max(detected_circles, key=lambda b: b[3] * b[4])
    else:
        best = max(detected_circles, key=lambda b: b[3] * b[4])

    if best is not None:
        return best[0], best[1]
    return None, None

# ═════════════════════════════════════════════════════════════════════════════
# TRAJECTORY CLEANUP (from Ball_Tracker_1.py)
# ═════════════════════════════════════════════════════════════════════════════

def clean_trajectory(pts, max_neighbour_dist=None):
    """Remove outlier points that create sharp spikes in the ball path."""
    if len(pts) < 4:
        return pts

    dists = [np.linalg.norm(np.array(pts[i]) - np.array(pts[i - 1]))
             for i in range(1, len(pts))]

    if max_neighbour_dist is None:
        median_d = float(np.median(dists))
        max_neighbour_dist = max(median_d * 2.5, 30)

    cleaned = [pts[0]]

    for i in range(1, len(pts) - 1):
        d_prev = np.linalg.norm(np.array(pts[i]) - np.array(pts[i - 1]))
        d_next = np.linalg.norm(np.array(pts[i]) - np.array(pts[i + 1]))
        if d_prev <= max_neighbour_dist or d_next <= max_neighbour_dist:
            cleaned.append(pts[i])

    cleaned.append(pts[-1])

    if len(cleaned) >= 4:
        dists2 = [np.linalg.norm(np.array(cleaned[i]) - np.array(cleaned[i - 1]))
                  for i in range(1, len(cleaned))]
        median_d2 = float(np.median(dists2))
        threshold2 = max(median_d2 * 3.0, 40)
        final = [cleaned[0]]
        for i in range(1, len(cleaned) - 1):
            d_prev = np.linalg.norm(np.array(cleaned[i]) - np.array(cleaned[i - 1]))
            d_next = np.linalg.norm(np.array(cleaned[i]) - np.array(cleaned[i + 1]))
            if d_prev <= threshold2 or d_next <= threshold2:
                final.append(cleaned[i])
        final.append(cleaned[-1])
        cleaned = final

    return cleaned

# ═════════════════════════════════════════════════════════════════════════════
# BALL TRAJECTORY SCORING (from Ball_Tracker_1.py)
# ═════════════════════════════════════════════════════════════════════════════

def detect_pitch_point(points):
    """Detect bounce / pitch vertex (sign change in dy)."""
    if len(points) < 5:
        return None

    ys = np.array([p[1] for p in points], dtype=float)
    dy = np.diff(ys)

    bounce_candidates = []
    for i in range(1, len(dy)):
        if dy[i - 1] > 0 and dy[i] < 0:
            bounce_candidates.append(i)

    if bounce_candidates:
        best = max(bounce_candidates, key=lambda idx: ys[idx])
        if 2 <= best <= len(points) - 3:
            return (best, points[best])

    max_y_idx = int(np.argmax(ys))
    if 2 <= max_y_idx <= len(points) - 3:
        return (max_y_idx, points[max_y_idx])

    return None


def score_line(points, frame_width):
    """Score bowling line (0-10) based on lateral end position."""
    if len(points) < 2:
        return 5.0, "Unknown"

    n = max(3, len(points) // 4)
    end_x = np.mean([p[0] for p in points[-n:]])
    center_x = frame_width / 2.0
    offset = abs(end_x - center_x) / (frame_width / 2.0)
    side = "Off" if end_x > center_x else "Leg"

    if   offset < 0.02: score, zone = 7.0, "Middle Stump"
    elif offset < 0.10: score, zone = 9.5, f"{side} Stump"
    elif offset < 0.20: score, zone = 8.0, f"Outside {side}"
    elif offset < 0.35: score, zone = 5.5, f"Wide {side}"
    else:                score, zone = 3.0, f"Very Wide {side}"

    if side == "Off" and score >= 7:
        score = min(10.0, score + 0.5)

    return round(score, 1), zone


def score_length(points, frame_height, pitch_point=None):
    """Score bowling length (0-10) based on vertical bounce ratio."""
    if pitch_point is not None:
        pitch_y = pitch_point[1][1]
    elif len(points) >= 3:
        pitch_y = max(p[1] for p in points)
    else:
        return 5.0, "Unknown"

    ratio = pitch_y / frame_height

    if   ratio < 0.25: score, length = 3.0, "Short / Bouncer"
    elif ratio < 0.40: score, length = 7.5, "Back of Length"
    elif ratio < 0.60: score, length = 10.0, "Good Length"
    elif ratio < 0.75: score, length = 6.0, "Full"
    elif ratio < 0.88: score, length = 8.5, "Yorker"
    else:               score, length = 2.5, "Full Toss"

    return round(score, 1), length


def score_swing(points):
    """Score lateral swing movement (0-10)."""
    if len(points) < 4:
        return 0.0, "No Data"

    start = np.array(points[0], dtype=float)
    end   = np.array(points[-1], dtype=float)
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)
    if line_len < 1:
        return 0.0, "No Movement"

    line_unit = line_vec / line_len
    devs = []
    for p in points:
        v = np.array(p, dtype=float) - start
        perp = v - np.dot(v, line_unit) * line_unit
        devs.append(np.linalg.norm(perp))

    ratio = max(devs) / line_len

    if   ratio < 0.01: return 2.0,  "Straight"
    elif ratio < 0.03: return 5.0,  "Slight Movement"
    elif ratio < 0.06: return 7.5,  "Good Swing"
    elif ratio < 0.10: return 9.0,  "Heavy Swing"
    elif ratio < 0.15: return 10.0, "Prodigious Swing"
    else:              return 8.0,  "Extreme Movement"


def score_speed(points, fps=20):
    """Score ball delivery speed (0-10)."""
    if len(points) < 2:
        return 5.0, "Unknown"

    disps = [np.linalg.norm(np.array(points[i]) - np.array(points[i - 1]))
             for i in range(1, len(points))]
    pps = np.mean(disps) * fps

    if   pps < 50:  return 3.0, "Slow"
    elif pps < 100: return 5.0, "Medium"
    elif pps < 200: return 6.5, "Medium-Fast"
    elif pps < 350: return 7.5, "Fast"
    elif pps < 500: return 8.5, "Express"
    else:           return 9.5, "Thunderbolt"


def score_consistency(points):
    """Score delivery consistency/smoothness (0-10)."""
    if len(points) < 5:
        return 7.0, "Insufficient Data"

    angles = []
    for i in range(1, len(points) - 1):
        v1 = np.array(points[i], dtype=float) - np.array(points[i - 1], dtype=float)
        v2 = np.array(points[i + 1], dtype=float) - np.array(points[i], dtype=float)
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 > 0 and l2 > 0:
            cos_a = np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0)
            angles.append(np.degrees(np.arccos(cos_a)))

    if not angles:
        return 7.0, "Insufficient Data"

    avg = np.mean(angles)
    if   avg < 5:  return 10.0, "Very Smooth"
    elif avg < 15: return 8.5,  "Smooth"
    elif avg < 30: return 7.0,  "Moderate"
    elif avg < 50: return 5.0,  "Inconsistent"
    else:          return 3.0,  "Erratic"


def compute_delivery_score(points, frame_w, frame_h, fps=20):
    """Generate overall scorecard metrics."""
    pitch_pt = detect_pitch_point(points)
    line_s   = score_line(points, frame_w)
    length_s = score_length(points, frame_h, pitch_pt)
    swing_s  = score_swing(points)
    speed_s  = score_speed(points, fps)
    cons_s   = score_consistency(points)

    composite = (line_s[0] * 0.30 + length_s[0] * 0.30 +
                 swing_s[0] * 0.20 + speed_s[0] * 0.10 + cons_s[0] * 0.10)

    if   composite >= 9.0: grade = "S  (World Class)"
    elif composite >= 8.0: grade = "A  (Excellent)"
    elif composite >= 7.0: grade = "B+ (Very Good)"
    elif composite >= 6.0: grade = "B  (Good)"
    elif composite >= 5.0: grade = "C  (Average)"
    elif composite >= 4.0: grade = "D  (Below Avg)"
    else:                   grade = "F  (Poor)"

    return {
        'line': line_s, 'length': length_s, 'swing': swing_s,
        'speed': speed_s, 'consistency': cons_s,
        'composite': round(composite, 1), 'grade': grade,
        'pitch_point': pitch_pt,
    }


def draw_scorecard_overlay(img, scores):
    """Draw the premium semi-transparent scorecard panel overlay."""
    h, w = img.shape[:2]
    pw, ph = 340, 340
    margin = 15
    px = max(5, w - pw - margin)
    py = margin

    overlay = img.copy()
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)

    cv2.rectangle(img, (px, py), (px + pw, py + ph), (0, 140, 255), 2, cv2.LINE_AA)

    cv2.putText(img, "DELIVERY SCORECARD", (px + 40, py + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 210, 255), 2, cv2.LINE_AA)
    cv2.line(img, (px + 10, py + 38), (px + pw - 10, py + 38), (0, 140, 255), 1, cv2.LINE_AA)

    entries = [
        ("Line",        scores['line'][0],        scores['line'][1]),
        ("Length",       scores['length'][0],      scores['length'][1]),
        ("Swing",       scores['swing'][0],        scores['swing'][1]),
        ("Speed",       scores['speed'][0],        scores['speed'][1]),
        ("Consistency", scores['consistency'][0],  scores['consistency'][1]),
    ]

    y = py + 64
    gap = 44

    for label, sc, desc in entries:
        if   sc >= 8: bc = (0, 210, 0)
        elif sc >= 6: bc = (0, 200, 255)
        elif sc >= 4: bc = (0, 140, 255)
        else:         bc = (0, 0, 210)

        cv2.putText(img, f"{label}:", (px + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)

        bx, bw, bh = px + 130, 125, 14
        cv2.rectangle(img, (bx, y - 12), (bx + bw, y + 2), (55, 55, 55), -1)
        fw = int(bw * sc / 10.0)
        if fw > 0:
            cv2.rectangle(img, (bx, y - 12), (bx + fw, y + 2), bc, -1)

        cv2.putText(img, f"{sc}/10", (bx + bw + 8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, desc, (px + 12, y + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 140, 140), 1, cv2.LINE_AA)
        y += gap

    y += 2
    cv2.line(img, (px + 10, y - 12), (px + pw - 10, y - 12), (0, 140, 255), 1, cv2.LINE_AA)

    comp = scores['composite']
    cc = (0, 255, 100) if comp >= 8 else (0, 220, 255) if comp >= 6 else (0, 100, 255)
    cv2.putText(img, f"OVERALL: {comp}/10", (px + 12, y + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, cc, 2, cv2.LINE_AA)
    cv2.putText(img, f"Grade: {scores['grade']}", (px + 12, y + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)

    pp = scores.get('pitch_point')
    if pp is not None:
        pt = pp[1]
        cv2.drawMarker(img, pt, (0, 255, 255), cv2.MARKER_DIAMOND, 18, 2, cv2.LINE_AA)
        cv2.putText(img, "Pitch", (pt[0] + 12, pt[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

    return img

# ═════════════════════════════════════════════════════════════════════════════
# SMOOTH 3D TUBE DRAWING (from Ball_Tracker_1.py)
# ═════════════════════════════════════════════════════════════════════════════

def smooth_trajectory(points, num_samples=500):
    """Fit a cubic spline through the detected points and return smooth coords."""
    if len(points) < 4:
        return points

    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)

    unique_x, inverse = np.unique(xs, return_inverse=True)
    unique_y = np.zeros_like(unique_x)
    counts = np.zeros_like(unique_x)
    for i, idx in enumerate(inverse):
        unique_y[idx] += ys[i]
        counts[idx] += 1
    unique_y /= counts

    if len(unique_x) < 4:
        return points

    cs = CubicSpline(unique_x, unique_y)
    x_new = np.linspace(unique_x[0], unique_x[-1], num_samples)
    y_new = cs(x_new)

    return [(int(round(x)), int(round(y))) for x, y in zip(x_new, y_new)]


def draw_3d_tube_trajectory(img, points, tube_radius=7):
    """Draw a glossy 3D tube along trajectory points."""
    if len(points) < 2:
        return img

    shadow_color = (20,  20,  80)
    body_color   = (30,  30, 180)
    mid_color    = (80,  80, 220)
    spec_color   = (160, 160, 255)
    rim_color    = (220, 220, 255)

    r = tube_radius

    for i in range(len(points) - 1):
        cv2.line(img, points[i], points[i+1], shadow_color, r * 2 + 4, cv2.LINE_AA)
    for i in range(len(points) - 1):
        cv2.line(img, points[i], points[i+1], body_color, r * 2, cv2.LINE_AA)

    off3 = 1
    for i in range(len(points) - 1):
        p1 = (points[i][0] - off3,   points[i][1] - off3)
        p2 = (points[i+1][0] - off3, points[i+1][1] - off3)
        cv2.line(img, p1, p2, mid_color, r, cv2.LINE_AA)

    off4 = 2
    for i in range(len(points) - 1):
        p1 = (points[i][0] - off4,   points[i][1] - off4)
        p2 = (points[i+1][0] - off4, points[i+1][1] - off4)
        cv2.line(img, p1, p2, spec_color, max(r - 2, 2), cv2.LINE_AA)

    off5 = 3
    for i in range(len(points) - 1):
        p1 = (points[i][0] - off5,   points[i][1] - off5)
        p2 = (points[i+1][0] - off5, points[i+1][1] - off5)
        cv2.line(img, p1, p2, rim_color, max(r - 4, 1), cv2.LINE_AA)

    return img


def draw_3d_sphere(img, center, max_radius):
    """Draw a glossy sphere cap at trajectory endpoints."""
    r = max_radius
    cv2.circle(img, center, r,                     (15,  15,  70),  -1, cv2.LINE_AA)
    cv2.circle(img, center, int(r * 0.85),         (30,  30, 170),  -1, cv2.LINE_AA)
    high = (center[0] - int(r * 0.15), center[1] - int(r * 0.15))
    cv2.circle(img, high,   int(r * 0.45),         (100, 100, 255), -1, cv2.LINE_AA)
    spec = (center[0] - int(r * 0.28), center[1] - int(r * 0.28))
    cv2.circle(img, spec,   int(r * 0.18),         (230, 230, 255), -1, cv2.LINE_AA)

# ═════════════════════════════════════════════════════════════════════════════
# HUD HELPERS (from bowling_live_scorer.py)
# ═════════════════════════════════════════════════════════════════════════════

def score_color(score):
    """Green -> Yellow -> Red depending on quality."""
    if score >= 7:
        return (0, 220, 0)
    elif score >= 4:
        return (0, 200, 220)
    else:
        return (0, 60, 220)


def draw_hud(frame, state, score, frames_done, total_frames, score_history):
    """Draw the live pose-scorer HUD overlay."""
    h, w = frame.shape[:2]

    # Semi-transparent top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    if state == "idle":
        status_txt = "READY - Press SPACE to record delivery"
        status_col = (180, 180, 180)
    elif state == "recording":
        pct = int(100 * frames_done / total_frames)
        status_txt = f"RECORDING ... {pct}%  ({frames_done}/{total_frames} frames)"
        status_col = (50, 50, 220)
        # Progress bar
        bar_w = int(w * frames_done / total_frames)
        cv2.rectangle(frame, (0, 65), (bar_w, 70), (50, 50, 220), -1)
    else:
        status_txt = "SCORED"
        status_col = (50, 200, 50)

    cv2.putText(frame, status_txt, (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_col, 2, cv2.LINE_AA)

    cv2.putText(frame, "Q=quit  SPACE=record", (14, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1, cv2.LINE_AA)

    # Score panel (bottom-left)
    if score is not None:
        panel_h, panel_w = 120, 240
        panel_y = h - panel_h - 10
        panel_x = 10
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay2, 0.65, frame, 0.35, 0, frame)

        col = score_color(score)
        cv2.putText(frame, "DELIVERY SCORE", (panel_x + 10, panel_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, f"{score:.2f} / 10", (panel_x + 10, panel_y + 72),
                    cv2.FONT_HERSHEY_DUPLEX, 1.6, col, 3, cv2.LINE_AA)

        stars = int(round(score / 2))
        stars = max(0, min(5, stars))
        star_str = "*" * stars + "." * (5 - stars)
        cv2.putText(frame, star_str, (panel_x + 10, panel_y + 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)

        if score_history:
            avg = sum(score_history) / len(score_history)
            bar_x = panel_x + panel_w + 14
            bar_y = panel_y
            bw, bh = 20, panel_h
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bw, bar_y + bh), (50, 50, 50), -1)
            filled = int(bh * avg / 10)
            cv2.rectangle(frame, (bar_x, bar_y + bh - filled),
                          (bar_x + bw, bar_y + bh), score_color(avg), -1)
            cv2.putText(frame, f"{avg:.1f}", (bar_x - 4, bar_y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)

    return frame

# ═════════════════════════════════════════════════════════════════════════════
# MAIN UNIFIED PIPELINE
# ═════════════════════════════════════════════════════════════════════════════

def main(video_path=None):
    # Resolve relative video path inside SCRIPT_DIR
    if video_path and not os.path.isabs(video_path):
        resolved_path = os.path.join(SCRIPT_DIR, video_path)
        if os.path.exists(resolved_path):
            video_path = resolved_path

    print(f"Processing video: {video_path}")

    # Load ML Model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at '{MODEL_PATH}'. Run train_bowling_model.py first.")

    model = joblib.load(MODEL_PATH)
    print(f"[OK] Model loaded from {MODEL_PATH}")

    # Load feature columns
    with open(FEATURE_COLS_PATH) as f:
        feature_cols = [line.strip() for line in f if line.strip()]
    print(f"[OK] {len(feature_cols)} feature columns loaded")

    # MediaPipe setup
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video stream or file: {video_path}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 20

    # Output Video Setup
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    output_video_name = os.path.join(SCRIPT_DIR, f"{base_name}_with_bounding_boxes.mp4")
    out_writer = None

    # Pipeline States
    state = "idle"
    frame_buffer = []
    prev_lm = None
    last_score = None
    score_history = []

    trajectory_points = []
    radius_points = []
    processed_frames = []

    fps_timer = time.time()
    fps_count = 0
    fps_val = 0.0

    print("\n-- Controls -------------------------------------------")
    print("  SPACE  -> start recording a delivery")
    print("  Q      -> quit")
    print("---------------------------------------------------\n")

    show_window = True
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # Init VideoWriter on first frame
        if out_writer is None:
            out_writer = cv2.VideoWriter(output_video_name, cv2.VideoWriter_fourcc(*'mp4v'), video_fps, (w, h))

        # ── 1. MediaPipe Pose skeleton ──
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        if result.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 200, 255), thickness=2, circle_radius=3
                ),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 130, 255), thickness=2
                ),
            )

            lms = result.pose_landmarks.landmark
            feat = extract_frame_features(lms, prev_lm, w, h)
            prev_lm = lms

            if state == "recording":
                frame_buffer.append(feat)

                if len(frame_buffer) >= DEFAULT_FRAMES:
                    # Score delivery
                    X = aggregate_frames(frame_buffer, feature_cols)
                    X = np.nan_to_num(X, nan=0.0)
                    pred = float(model.predict(X)[0])
                    pred = max(0.0, min(10.0, pred))

                    last_score = pred
                    score_history.append(pred)
                    if len(score_history) > SCORE_HISTORY_LEN:
                        score_history.pop(0)

                    # Print to terminal
                    print(f"\n{'-'*44}")
                    print(f"  DELIVERY SCORE : {pred:.2f} / 10")
                    tier = (
                        "EXCELLENT" if pred >= 8
                        else "GOOD" if pred >= 6
                        else "AVERAGE" if pred >= 4
                        else "POOR"
                    )
                    print(f"  Quality tier   : {tier}")
                    print(f"{'-'*44}\n")

                    frame_buffer = []
                    state = "idle"
        else:
            prev_lm = None

        # ── 2. Red Ball Detection (Frame-by-Frame Bounding Box & Circle) ──
        ball_center, ball_radius = detect_ball_in_frame(frame, trajectory_points)
        if ball_center is not None:
            trajectory_points.append(ball_center)
            radius_points.append(ball_radius)

            # Draw detection bounding box and circle directly in running feed (as in Ball_Tracker_1.py)
            bw = 4 * ball_radius
            bx, by = ball_center
            cv2.circle(frame, ball_center, ball_radius, (255, 0, 0), 2)
            cv2.rectangle(frame, (bx - bw // 2, by - bw // 2), (bx + bw // 2, by + bw // 2), (0, 0, 255), 3)

        # ── 3. FPS Counter ──
        fps_count += 1
        if time.time() - fps_timer >= 1.0:
            fps_val = fps_count
            fps_count = 0
            fps_timer = time.time()

        cv2.putText(
            frame,
            f"{fps_val} FPS",
            (w - 100, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (160, 160, 160),
            1,
            cv2.LINE_AA
        )

        # ── 4. HUD overlay ──
        frame = draw_hud(frame, state, last_score, len(frame_buffer), DEFAULT_FRAMES, score_history)

        # Keep frame copy for output video and final image extraction
        processed_frames.append(frame.copy())

        # Write to video
        if out_writer is not None:
            out_writer.write(frame)

        # Display Frame
        if show_window:
            try:
                cv2.imshow("image", frame)
                key = cv2.waitKey(50) & 0xFF
                if key == ord('q') or key == 27:
                    break
                elif key == ord(' '):
                    if state == "idle":
                        state = "recording"
                        frame_buffer = []
                        print(f"* Recording delivery ({DEFAULT_FRAMES} frames) ...")
            except cv2.error:
                print("Running in headless/unsupported display environment. Skipping visual rendering...")
                show_window = False

    cap.release()
    if out_writer is not None:
        out_writer.release()
    cv2.destroyAllWindows()
    pose.close()

    # ═════════════════════════════════════════════════════════════════════════════
    # POST-PROCESSING
    # ═════════════════════════════════════════════════════════════════════════════

    # ── Trajectory Cleanup ──
    if len(trajectory_points) >= 4:
        original_count = len(trajectory_points)
        trajectory_points = clean_trajectory(trajectory_points)
        removed = original_count - len(trajectory_points)
        if removed > 0:
            print(f"Trajectory cleanup: removed {removed} outlier point(s), "
                  f"{len(trajectory_points)} points remain.")

    # ── Build & Save final tracked image (tracked_bowl_image.png) ──
    if len(processed_frames) > 0:
        trajectory_img = processed_frames[-1].copy()

        if len(trajectory_points) > 3:
            # Fit cubic spline & draw glossy tube + spheres
            smooth_pts = smooth_trajectory(trajectory_points, num_samples=600)
            draw_3d_tube_trajectory(trajectory_img, smooth_pts, tube_radius=7)
            draw_3d_sphere(trajectory_img, smooth_pts[0], 9)
            draw_3d_sphere(trajectory_img, smooth_pts[-1], 9)

            cv2.putText(trajectory_img, "Start",
                        (smooth_pts[0][0] + 12, smooth_pts[0][1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
            cv2.putText(trajectory_img, "End",
                        (smooth_pts[-1][0] + 12, smooth_pts[-1][1] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)
        elif len(trajectory_points) > 1:
            draw_3d_tube_trajectory(trajectory_img, trajectory_points, tube_radius=7)

        # Compute & Overlay Delivery scorecard
        img_h, img_w = trajectory_img.shape[:2]
        if len(trajectory_points) >= 4:
            scores = compute_delivery_score(trajectory_points, img_w, img_h, fps=video_fps)

            # Print scorecard to console (exact double-line box format)
            print("\n" + "=" * 55)
            print("          DELIVERY SCORECARD")
            print("=" * 55)
            print(f"  Line:         {scores['line'][0]:>5}/10   ({scores['line'][1]})")
            print(f"  Length:       {scores['length'][0]:>5}/10   ({scores['length'][1]})")
            print(f"  Swing:        {scores['swing'][0]:>5}/10   ({scores['swing'][1]})")
            print(f"  Speed:        {scores['speed'][0]:>5}/10   ({scores['speed'][1]})")
            print(f"  Consistency:  {scores['consistency'][0]:>5}/10   ({scores['consistency'][1]})")
            print("-" * 55)
            print(f"  OVERALL:      {scores['composite']:>5}/10")
            print(f"  Grade:        {scores['grade']}")
            if scores['pitch_point']:
                pt = scores['pitch_point'][1]
                print(f"  Pitch Point:  ({pt[0]}, {pt[1]})")
            print("=" * 55 + "\n")

            # Overlay on final image
            draw_scorecard_overlay(trajectory_img, scores)
        else:
            print("Not enough trajectory points to compute delivery score.")

        # Save the final static summary image
        output_image_path = os.path.join(SCRIPT_DIR, "tracked_bowl_image.png")
        cv2.imwrite(output_image_path, trajectory_img)
        print(f"Saved tracked trajectory image (with scorecard) as: {output_image_path}")

    print(f"Successfully processed {len(processed_frames)} frames. Output saved to: {output_video_name}")
    print("Session ended.\n")


if __name__ == "__main__":
    # ═════════════════════════════════════════════════════════════════════════
    # HARDCODED VIDEO PATH — WRITE / EDIT YOUR PATH HERE BEFORE RUNNING
    # ═════════════════════════════════════════════════════════════════════════
    video_path = "bilal_2.mp4"

    main(video_path=video_path)
