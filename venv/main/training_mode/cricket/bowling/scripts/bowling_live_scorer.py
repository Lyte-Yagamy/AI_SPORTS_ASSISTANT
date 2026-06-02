# """
# Bowling Action Live Scorer
# ===========================
# Opens the webcam, runs MediaPipe Pose on every frame, buffers a delivery
# window (default 60 frames after the trigger key is pressed), aggregates
# the same features used at training time, feeds them to the saved model,
# and prints / overlays the predicted score (0-10).

# Requirements
# ------------
#   pip install opencv-python mediapipe joblib scikit-learn numpy

# Usage
# -----
#   python bowling_live_scorer.py               # uses webcam 0
#   python bowling_live_scorer.py --cam 1       # alternate camera index
#   python bowling_live_scorer.py --frames 60   # frames to capture per delivery

# Keys
# ----
#   SPACE  – start recording a delivery (LED turns red)
#   Q      – quit
# """

import cv2
import mediapipe as mp
import numpy as np
import joblib
import argparse
import time
import math
import os

# ── Config ────────────────────────────────────────────────────────────────────
SCRIPT_DIR        = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR        = os.path.join(SCRIPT_DIR, "..", "models")
MODEL_PATH        = os.path.join(MODELS_DIR, "bowling_scorer.joblib")
FEATURE_COLS_PATH = os.path.join(MODELS_DIR, "feature_cols.txt")
DEFAULT_FRAMES    = 60          # frames per delivery (matches training)
SCORE_HISTORY     = 5           # rolling average of last N scores for display

# ── MediaPipe landmark indices (BlazePose 33-point model) ─────────────────────
MP_NOSE            = 0
MP_L_SHOULDER      = 11
MP_R_SHOULDER      = 12
MP_L_ELBOW         = 13
MP_R_ELBOW         = 14
MP_L_WRIST         = 15
MP_R_WRIST         = 16
MP_L_HIP           = 23
MP_R_HIP           = 24
MP_L_KNEE          = 25
MP_R_KNEE          = 26
MP_L_ANKLE         = 27
MP_R_ANKLE         = 28


# ─────────────────────────────────────────────────────────────────────────────
# Geometry helpers
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Extract per-frame features (must mirror training-time feature columns)
# ─────────────────────────────────────────────────────────────────────────────

def extract_frame_features(landmarks, prev_landmarks, w, h):
    """
    Returns a dict matching the numeric FEATURE_COLS used at training time.
    Columns that were categorical / ID / target are excluded.
    """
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
    wrist_cock_angle    = angle_3pts(elbow_r, wrist_r, wrist_l)           # proxy
    shoulder_rot_angle  = angle_3pts(shoulder_l, shoulder_r, hip_r)
    trunk_lean_angle    = angle_3pts(shoulder_r, hip_r, ankle_r)
    front_knee_angle    = angle_3pts(hip_l, knee_l, ankle_l)
    back_knee_angle     = angle_3pts(hip_r, knee_r, ankle_r)
    stride_angle        = angle_3pts(hip_r, ankle_l, ankle_r)
    hip_drive_angle     = angle_3pts(knee_r, hip_r, shoulder_r)

    # Derived
    hip_shoulder_sep    = np.linalg.norm(hip_r - shoulder_r)
    head_alignment      = abs(nose[0] - (shoulder_r[0] + shoulder_l[0]) / 2)
    bowl_arm_height     = shoulder_r[1] - wrist_r[1]          # positive = arm up
    follow_through_ext  = np.linalg.norm(wrist_r - hip_r)
    com_x               = ((hip_r + hip_l) / 2)[0]
    com_y               = ((hip_r + hip_l) / 2)[1]
    hip_shoulder_sep_deg = angle_3pts(hip_r, hip_l, shoulder_r)
    arm_bowl_symmetry   = abs(np.linalg.norm(shoulder_r - wrist_r) -
                              np.linalg.norm(shoulder_l - wrist_l))
    balance_score_feat  = 1.0 / (1.0 + abs(com_x - w / 2) / w)

    return {
        "phase_label":         0,          # constant; matches training dataset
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
        # 3-D coordinates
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


# ─────────────────────────────────────────────────────────────────────────────
# Aggregate a list of frame-feature dicts → single row (mean/std/min/max)
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# HUD drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

def score_color(score):
    """Green -> Yellow -> Red depending on quality."""
    if score >= 7:
        return (0, 220, 0)
    elif score >= 4:
        return (0, 200, 220)
    else:
        return (0, 60, 220)


def draw_hud(frame, state, score, frames_done, total_frames, score_history):
    h, w = frame.shape[:2]

    # Semi-transparent top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # Status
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

        # Star rating
        stars = int(round(score / 2))
        stars = max(0, min(5, stars))
        star_str = "*" * stars + "." * (5 - stars)
        cv2.putText(frame, star_str, (panel_x + 10, panel_y + 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)

        # Smoothed score bar (rolling average)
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


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(cam_idx=0, n_frames=DEFAULT_FRAMES, video_path=None):

    # Load model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at '{MODEL_PATH}'. Run train_bowling_model.py first."
        )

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

    # --------------------------------------------------------
    # Video source selection
    # --------------------------------------------------------
    if video_path is not None:
        print(f"[INFO] Opening video file: {video_path}")
        cap = cv2.VideoCapture(video_path)
    else:
        print(f"[INFO] Opening webcam: {cam_idx}")
        cap = cv2.VideoCapture(cam_idx)

    if not cap.isOpened():
        raise RuntimeError("Cannot open camera/video source")

    # Set webcam resolution only for live camera
    if video_path is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\n-- Controls -------------------------------------------")
    print("  SPACE  -> start recording a delivery")
    print("  Q      -> quit")
    print("---------------------------------------------------\n")

    state = "idle"
    frame_buffer = []
    prev_lm = None
    last_score = None
    score_history = []

    fps_timer = time.time()
    fps_count = 0
    fps_val = 0.0

    while True:

        # --------------------------------------------------------
        # Read frame
        # --------------------------------------------------------
        ret, frame = cap.read()

        if not ret:
            print("[INFO] Video ended or frame read failed.")
            break

        h, w = frame.shape[:2]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(rgb)

        # --------------------------------------------------------
        # Draw skeleton
        # --------------------------------------------------------
        if result.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 200, 255),
                    thickness=2,
                    circle_radius=3
                ),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 130, 255),
                    thickness=2
                ),
            )

        # --------------------------------------------------------
        # Feature extraction
        # --------------------------------------------------------
        if result.pose_landmarks:

            lms = result.pose_landmarks.landmark

            feat = extract_frame_features(
                lms,
                prev_lm,
                w,
                h
            )

            prev_lm = lms

            if state == "recording":

                frame_buffer.append(feat)

                if len(frame_buffer) >= n_frames:

                    # Aggregate features
                    X = aggregate_frames(frame_buffer, feature_cols)

                    X = np.nan_to_num(X, nan=0.0)

                    pred = float(model.predict(X)[0])

                    pred = max(0.0, min(10.0, pred))

                    last_score = pred

                    score_history.append(pred)

                    if len(score_history) > SCORE_HISTORY:
                        score_history.pop(0)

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

        # --------------------------------------------------------
        # FPS Counter
        # --------------------------------------------------------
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

        # --------------------------------------------------------
        # HUD
        # --------------------------------------------------------
        frame = draw_hud(
            frame,
            state,
            last_score,
            len(frame_buffer),
            n_frames,
            score_history
        )

        cv2.imshow("Bowling Action Scorer", frame)

        # --------------------------------------------------------
        # Keyboard controls
        # --------------------------------------------------------
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == 27:
            break

        elif key == ord(" "):

            if state == "idle":

                state = "recording"

                frame_buffer = []

                print(f"* Recording delivery ({n_frames} frames) ...")

    # --------------------------------------------------------
    # Cleanup
    # --------------------------------------------------------
    cap.release()

    cv2.destroyAllWindows()

    pose.close()

    print("Session ended.")

if __name__ == "__main__":

    main(
        video_path=r"C:\Users\santo\OneDrive\Desktop\sports-assistant\venv\main\training_mode\cricket\bowling\scripts\bowl_resize.mp4"
    )
