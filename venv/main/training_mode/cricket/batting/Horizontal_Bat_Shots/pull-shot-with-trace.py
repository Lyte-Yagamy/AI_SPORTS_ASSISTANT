# import sys
# sys.stdout.reconfigure(encoding='utf-8')

import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ================= CONFIG =================
SHOT_VEL_THRESHOLD  = 0.015
SUSTAINED_FRAMES    = 5
SHOT_WINDOW         = 3
STANCE_DURATION     = 2.5
FOLLOW_THROUGH_TIME = 1.5
DELAY_BEFORE_STANCE = 4   # seconds
SHOW_TRACE          = True   # toggle wrist trace overlay on/off
VIDEO_PATH = None  # e.g., "video.mp4" to use a video file, or None to use webcam
# ==========================================

# -------- Angle Calculation --------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

# -------- Thumbs Up Detection --------
def is_thumbs_up(hand_landmarks):
    thumb_tip  = hand_landmarks.landmark[4]
    thumb_ip   = hand_landmarks.landmark[3]
    index_tip  = hand_landmarks.landmark[8]
    index_pip  = hand_landmarks.landmark[6]
    middle_tip = hand_landmarks.landmark[12]
    middle_pip = hand_landmarks.landmark[10]
    ring_tip   = hand_landmarks.landmark[16]
    ring_pip   = hand_landmarks.landmark[14]
    pinky_tip  = hand_landmarks.landmark[20]
    pinky_pip  = hand_landmarks.landmark[18]

    thumb_up    = thumb_tip.y < thumb_ip.y
    others_down = (index_tip.y  > index_pip.y  and
                   middle_tip.y > middle_pip.y and
                   ring_tip.y   > ring_pip.y   and
                   pinky_tip.y  > pinky_pip.y)

    return thumb_up and others_down

# -------- Visibility Check --------
def is_visibility_good(lm):
    important_ids = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    vis = [lm[i].visibility for i in important_ids]
    return sum(vis) / len(vis) > 0.55

# -------- Gradual Scoring --------
def gradual_score(value, ideal, tolerance, max_score):
    deviation = (value - ideal) / tolerance
    score = max_score * (1 - deviation ** 2)
    return max(0, round(score, 2))

# -------- Trace: Normalise to body-relative coords --------
def normalise_trace(trace_points, ref_lm):
    """
    Normalise raw (x, y) wrist positions to body-relative units.
    Reference: back shoulder (lm[12]) as origin, shoulder-span as scale.
    This makes scores camera-distance-independent.
    """
    shoulder_span = abs(ref_lm[11].x - ref_lm[12].x)
    if shoulder_span < 1e-6:
        shoulder_span = 0.2   # fallback to avoid division by zero
    origin_x = ref_lm[12].x
    origin_y = ref_lm[12].y
    return [
        ((p[0] - origin_x) / shoulder_span,
         (p[1] - origin_y) / shoulder_span)
        for p in trace_points
    ]

# -------- Trace: Generate ideal pull-shot arc (for overlay) --------
def generate_ideal_arc(start_raw, frame_shape):
    """
    Returns a list of pixel points forming the 'textbook' pull shot arc:
    rises up then sweeps horizontally to the leg side.
    """
    H, W = frame_shape[:2]
    x0 = int(start_raw[0] * W)
    y0 = int(start_raw[1] * H)
    pts = []
    for t in np.linspace(0, 1, 40):
        x = int(x0 - t * 0.4 * W)                              # sweeps leg-side
        y = int(y0 - math.sin(t * math.pi) * 0.25 * H)         # arcs up then down
        pts.append([x, y])
    return np.array(pts, np.int32)

# -------- Trace: Compute geometric descriptors + score --------
def score_trace_shape(trace_points, ref_lm):
    """
    Scores the wrist trace on three geometric properties:
      1. Peak height  — bat must rise to meet the short ball
      2. Arc smoothness — consistent swing plane (low angular deviation)
      3. Horizontal sweep — bat wraps to leg side (Δx across the body)

    Returns (trace_shape_score /7, feedback_list, descriptor_dict)
    """
    if len(trace_points) < 5:
        return 0, ["Not enough trace data to evaluate shape"], {}

    norm = normalise_trace(trace_points, ref_lm)

    # --- 1. Peak height (screen y is inverted: lower y value = higher on screen) ---
    peak_height = abs(min(p[1] for p in norm))
    PEAK_IDEAL, PEAK_TOL = 0.18, 0.08

    # --- 2. Arc smoothness: mean angular deviation between consecutive steps ---
    angles = []
    for i in range(1, len(norm) - 1):
        v1 = (norm[i][0] - norm[i-1][0], norm[i][1] - norm[i-1][1])
        v2 = (norm[i+1][0] - norm[i][0],  norm[i+1][1] - norm[i][1])
        n1 = math.hypot(*v1)
        n2 = math.hypot(*v2)
        if n1 > 1e-6 and n2 > 1e-6:
            dot = v1[0]*v2[0] + v1[1]*v2[1]
            ang = math.degrees(math.acos(max(-1.0, min(1.0, dot / (n1 * n2)))))
            angles.append(ang)
    mean_angular_dev = float(np.mean(angles)) if angles else 0.0
    SMOOTH_IDEAL, SMOOTH_TOL = 0.0, 18.0   # degrees

    # --- 3. Horizontal sweep: Δx from first to last normalised point ---
    horiz_sweep = norm[-1][0] - norm[0][0]
    SWEEP_IDEAL, SWEEP_TOL = 0.35, 0.12

    # --- Score each descriptor ---
    trace_peak_score   = gradual_score(peak_height,      PEAK_IDEAL,   PEAK_TOL,   3)
    trace_smooth_score = gradual_score(mean_angular_dev, SMOOTH_IDEAL, SMOOTH_TOL, 2)
    trace_sweep_score  = gradual_score(horiz_sweep,      SWEEP_IDEAL,  SWEEP_TOL,  2)
    trace_shape_score  = round(trace_peak_score + trace_smooth_score + trace_sweep_score, 2)

    # --- Rule-based feedback ---
    feedback = []
    if peak_height < PEAK_IDEAL - PEAK_TOL:
        feedback.append("Arc too flat — arm didn't rise to meet the short ball")
    if mean_angular_dev > SMOOTH_IDEAL + SMOOTH_TOL:
        feedback.append("Swing plane inconsistent — possible chicken-winging mid-shot")
    if horiz_sweep < SWEEP_IDEAL - SWEEP_TOL:
        feedback.append("Follow-through cut short — bat should wrap over front shoulder")

    descriptors = {
        "peak_height":      round(peak_height, 4),
        "mean_angular_dev": round(mean_angular_dev, 2),
        "horiz_sweep":      round(horiz_sweep, 4),
        "peak_score":       trace_peak_score,
        "smooth_score":     trace_smooth_score,
        "sweep_score":      trace_sweep_score,
    }

    return trace_shape_score, feedback, descriptors

# -------- MediaPipe Setup --------
mp_pose  = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

pose  = mp_pose.Pose()
hands = mp_hands.Hands(max_num_hands=1)

# Setup video frames tracking for deterministic virtual time
frame_count = 0
fps = 25.0  # default fallback

if VIDEO_PATH is not None:
    import os
    if not os.path.exists(VIDEO_PATH):
        print(f"\n❌ ERROR: The video file does not exist at the specified path: {VIDEO_PATH}")
        print("Please verify the file path. (Make sure to use double backslashes '\\\\' or forward slashes '/' in Windows paths).")
        exit()
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"\n❌ ERROR: OpenCV could not open/load the video file at: {VIDEO_PATH}")
        print("This could be due to a codec error, permissions issue, or corrupted file.")
        exit()
    
    # Get actual video FPS
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps > 0:
        fps = video_fps
        
    state             = "DELAY_BEFORE_STANCE"
    delay_start_time  = 0.0  # Virtual start time
    print("GET READY - HOLD POSITION (Auto-started from video)")
else:
    cap = cv2.VideoCapture(0)
    state             = "WAITING_FOR_SIGNAL"
    delay_start_time  = None
    print("SHOW 👍 TO START — PULL SHOT MODE")

# Use fast/adaptive timings for pre-recorded videos to prevent missing the action
delay_before_stance = 0.5 if VIDEO_PATH is not None else DELAY_BEFORE_STANCE
stance_duration     = 0.8 if VIDEO_PATH is not None else STANCE_DURATION

stance_start_time = None
follow_start_time = None

shot_detected     = False
sustained_counter = 0
prev_wrist        = None
prev_elbow_angle  = None

# Data buffers
stance_data  = []
exec_data    = []
follow_data  = []
trace_points = []   # raw (x, y) wrist positions, collected from RECORD_EXECUTION onward

# Snapshot of landmarks taken at the moment the shot is triggered —
# used as the normalisation reference for the trace.
trace_ref_lm   = None
shot_frame_idx = 0   # frame index when shot was triggered, for trace start reference
last_frame     = None

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    # Determine current time (virtual time for video, wall-clock time for webcam)
    if VIDEO_PATH is not None:
        current_time = frame_count / fps
    else:
        current_time = time.time()

    last_frame = frame.copy()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -------- HAND DETECTION --------
    if VIDEO_PATH is None:
        hand_result = hands.process(rgb)

        if state == "WAITING_FOR_SIGNAL":
            if hand_result.multi_hand_landmarks:
                for hand_landmarks in hand_result.multi_hand_landmarks:
                    if is_thumbs_up(hand_landmarks):
                        state            = "DELAY_BEFORE_STANCE"
                        delay_start_time = current_time
                        print("GET READY - HOLD POSITION")
                        break

    # -------- POSE DETECTION --------
    pose_result = pose.process(rgb)

    if pose_result.pose_landmarks:
        mp_draw.draw_landmarks(frame, pose_result.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

        lm = pose_result.pose_landmarks.landmark

        if not is_visibility_good(lm):
            cv2.putText(frame, "Adjust Position - Low Visibility",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Training Mode - PULL SHOT", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark Extraction — Pull Shot (side-on camera)
        # Front (left) : 11,13,15,23,25,27
        # Back  (right): 12,14,16,24,26,28
        # ------------------------------------------------------------------

        head = [lm[0].x, lm[0].y]

        shoulder_f = [lm[11].x, lm[11].y]
        elbow_f    = [lm[13].x, lm[13].y]
        wrist_f    = [lm[15].x, lm[15].y]
        hip_f      = [lm[23].x, lm[23].y]
        knee_f     = [lm[25].x, lm[25].y]
        ankle_f    = [lm[27].x, lm[27].y]

        shoulder_b = [lm[12].x, lm[12].y]
        elbow_b    = [lm[14].x, lm[14].y]
        wrist_b    = [lm[16].x, lm[16].y]
        hip_b      = [lm[24].x, lm[24].y]
        knee_b     = [lm[26].x, lm[26].y]
        ankle_b    = [lm[28].x, lm[28].y]

        # ---- Key Angles ----
        elbow_angle          = calculate_angle(shoulder_f, elbow_f, wrist_f)
        back_knee_angle      = calculate_angle(hip_b, knee_b, ankle_b)
        front_knee_angle     = calculate_angle(hip_f, knee_f, ankle_f)
        spine_angle          = calculate_angle(shoulder_f, hip_f, [hip_f[0], hip_f[1] - 0.1])
        hip_rotation_x       = abs(hip_f[0] - hip_b[0])
        shoulder_height_diff = abs(shoulder_f[1] - shoulder_b[1])

        wrist = wrist_f   # top-hand wrist used for bat-speed trigger

        # -------- DELAY BEFORE STANCE --------
        if state == "DELAY_BEFORE_STANCE":
            elapsed   = current_time - delay_start_time
            countdown = int(delay_before_stance - elapsed) + 1
            if countdown < 0:
                countdown = 0
            cv2.putText(frame, f"Starting in {countdown}...",
                        (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)
            if elapsed >= delay_before_stance:
                state             = "CHECK_STANCE"
                stance_start_time = current_time
                stance_data.clear()
                print("STARTING STANCE CAPTURE")

        # -------- STANCE PHASE --------
        if state == "CHECK_STANCE":
            stance_data.append((
                elbow_angle,
                back_knee_angle,
                spine_angle,
                front_knee_angle,
                hip_rotation_x,
                shoulder_height_diff
            ))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE PULL SHOT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((
                wrist,
                elbow_angle,
                back_knee_angle,
                spine_angle,
                ankle_b,
                head,
                ankle_f,
                front_knee_angle,
                hip_rotation_x,
                shoulder_height_diff
            ))

            # Collect trace from the very start of execution
            trace_points.append((wrist_f[0], wrist_f[1]))

            if prev_wrist is not None and prev_elbow_angle is not None:
                wrist_vel = math.dist(prev_wrist, wrist)
                elbow_vel = abs(elbow_angle - prev_elbow_angle)
            else:
                wrist_vel = 0
                elbow_vel = 0

            if wrist_vel > SHOT_VEL_THRESHOLD or elbow_vel > 8:
                sustained_counter += 1
            else:
                sustained_counter = 0

            if sustained_counter >= SUSTAINED_FRAMES:
                shot_detected     = True
                follow_start_time = current_time
                state             = "FOLLOW_THROUGH"
                # Save landmark snapshot at shot moment for trace normalisation
                trace_ref_lm = lm
                print("SHOT DETECTED - HOLD FOLLOW THROUGH")

            prev_wrist       = wrist
            prev_elbow_angle = elbow_angle

        # -------- FOLLOW THROUGH --------
        if state == "FOLLOW_THROUGH":
            follow_data.append((wrist, elbow_angle, back_knee_angle, spine_angle))

            # Continue collecting trace through the follow-through
            trace_points.append((wrist_f[0], wrist_f[1]))

            if current_time - follow_start_time >= FOLLOW_THROUGH_TIME:
                break

        # -------- LIVE TRACE OVERLAY (draw during execution/follow-through) --------
        if SHOW_TRACE and len(trace_points) > 1:
            H_f, W_f = frame.shape[:2]
            pts = np.array([[int(p[0] * W_f), int(p[1] * H_f)]
                            for p in trace_points], np.int32)
            cv2.polylines(frame, [pts], False, (0, 255, 255), 2)

    cv2.putText(frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Training Mode - PULL SHOT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()

# -------- Draw final trace + ideal arc on last frame --------
if SHOW_TRACE and last_frame is not None and len(trace_points) > 1:
    H_f, W_f = last_frame.shape[:2]

    # Actual trace — yellow
    pts = np.array([[int(p[0] * W_f), int(p[1] * H_f)]
                    for p in trace_points], np.int32)
    cv2.polylines(last_frame, [pts], False, (0, 255, 255), 2)

    # Ideal arc — green (starts from where the shot was triggered)
    ideal_pts = generate_ideal_arc(trace_points[0], last_frame.shape)
    cv2.polylines(last_frame, [ideal_pts], False, (0, 200, 0), 1)

    # Legend
    cv2.putText(last_frame, "Your trace",  (20, H_f - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(last_frame, "Ideal arc",   (20, H_f - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 0), 2)

    cv2.imshow("Trace Comparison - PULL SHOT", last_frame)
    cv2.waitKey(0)

cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ================================================================
# PULL SHOT — BIOMECHANICAL TARGETS
# (Full comments preserved from original — see inline)
# ================================================================

# -------- STANCE SCORE --------
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])
stance_spine      = np.mean([d[2] for d in stance_data])
stance_front_knee = np.mean([d[3] for d in stance_data])
stance_hip_w      = np.mean([d[4] for d in stance_data])

STANCE_ELBOW_IDEAL      = 145
STANCE_BACK_KNEE_IDEAL  = 155
STANCE_SPINE_IDEAL      = 10
STANCE_FRONT_KNEE_IDEAL = 158
STANCE_HIP_W_IDEAL      = 0.18

STANCE_ELBOW_TOL      = 25
STANCE_BACK_KNEE_TOL  = 20
STANCE_SPINE_TOL      = 12
STANCE_FRONT_KNEE_TOL = 18
STANCE_HIP_W_TOL      = 0.08

elbow_stance_score      = gradual_score(stance_elbow,      STANCE_ELBOW_IDEAL,      STANCE_ELBOW_TOL,      2)
back_knee_stance_score  = gradual_score(stance_back_knee,  STANCE_BACK_KNEE_IDEAL,  STANCE_BACK_KNEE_TOL,  3)
spine_stance_score      = gradual_score(stance_spine,      STANCE_SPINE_IDEAL,      STANCE_SPINE_TOL,      2)
front_knee_stance_score = gradual_score(stance_front_knee, STANCE_FRONT_KNEE_IDEAL, STANCE_FRONT_KNEE_TOL, 2)
hip_w_stance_score      = gradual_score(stance_hip_w,      STANCE_HIP_W_IDEAL,      STANCE_HIP_W_TOL,      1)

stance_score = round(
    elbow_stance_score + back_knee_stance_score + spine_stance_score +
    front_knee_stance_score + hip_w_stance_score, 2
)

# -------- EXECUTION SCORE --------
exec_elbow = np.mean([d[1] for d in exec_data])
exec_spine = np.mean([d[3] for d in exec_data])

hip_xs             = [d[8] for d in exec_data]
hip_rotation_delta = hip_xs[0] - hip_xs[-1]

exec_shoulder_diffs = [d[9] for d in exec_data]
exec_shoulder_tilt  = np.mean(exec_shoulder_diffs)

head_ys        = [d[5][1] for d in exec_data]
head_y_variance = np.std(head_ys)

EXEC_ELBOW_IDEAL         = 95
EXEC_SPINE_IDEAL         = 12
EXEC_HIP_ROTATION_IDEAL  = 0.05
EXEC_SHOULDER_TILT_IDEAL = 0.06
EXEC_HEAD_STEADY_IDEAL   = 0
EXEC_HEAD_STEADY_TOL     = 0.025

EXEC_ELBOW_TOL        = 35
EXEC_SPINE_TOL        = 15
EXEC_HIP_ROTATION_TOL = 0.07
EXEC_SHOULDER_TILT_TOL = 0.05

elbow_exec_score   = gradual_score(exec_elbow,         EXEC_ELBOW_IDEAL,        EXEC_ELBOW_TOL,        3)
spine_exec_score   = gradual_score(exec_spine,         EXEC_SPINE_IDEAL,        EXEC_SPINE_TOL,        3)
hip_rotation_score = gradual_score(hip_rotation_delta, EXEC_HIP_ROTATION_IDEAL, EXEC_HIP_ROTATION_TOL, 2)
head_steady_score  = gradual_score(head_y_variance,    EXEC_HEAD_STEADY_IDEAL,  EXEC_HEAD_STEADY_TOL,  2)

exec_score = round(elbow_exec_score + spine_exec_score + hip_rotation_score + head_steady_score, 2)

# -------- FOOTWORK SCORE --------
ankle_b_positions = [d[4] for d in exec_data]
ankle_f_positions = [d[6] for d in exec_data]

initial_back_ankle  = ankle_b_positions[0]
final_back_ankle    = ankle_b_positions[-1]
initial_front_ankle = ankle_f_positions[0]
final_front_ankle   = ankle_f_positions[-1]

back_ankle_disp      = math.dist(initial_back_ankle, final_back_ankle)
front_ankle_fwd_disp = abs(final_front_ankle[0] - initial_front_ankle[0])
front_ankle_lat_disp = abs(final_front_ankle[1] - initial_front_ankle[1])

exec_back_knee  = min([d[2] for d in exec_data])
exec_front_knee = min([d[7] for d in exec_data])

IDEAL_BACK_ANKLE     = 0.03
IDEAL_FRONT_FWD_DISP = 0.03
IDEAL_BACK_KNEE      = 125
IDEAL_FRONT_KNEE     = 130

BACK_ANKLE_TOL  = 0.05
FRONT_FWD_TOL   = 0.05
BACK_KNEE_TOL   = 25
FRONT_KNEE_TOL  = 25

back_anchor_score     = gradual_score(back_ankle_disp,     IDEAL_BACK_ANKLE,     BACK_ANKLE_TOL,  3)
front_no_stride_score = gradual_score(front_ankle_fwd_disp, IDEAL_FRONT_FWD_DISP, FRONT_FWD_TOL, 2)
back_knee_score       = gradual_score(exec_back_knee,       IDEAL_BACK_KNEE,      BACK_KNEE_TOL,  3)
front_knee_score      = gradual_score(exec_front_knee,      IDEAL_FRONT_KNEE,     FRONT_KNEE_TOL, 2)

foot_score = round(back_anchor_score + front_no_stride_score + back_knee_score + front_knee_score, 2)

# -------- FOLLOW THROUGH SCORE --------
wrist_positions = [d[0] for d in follow_data]
elbow_angles    = [d[1] for d in follow_data]
knee_angles     = [d[2] for d in follow_data]
spine_angles    = [d[3] for d in follow_data]

final_elbow        = np.mean(elbow_angles[-5:])
ELBOW_FINISH_IDEAL = 80
ELBOW_FINISH_TOL   = 40

spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 8

knee_variance      = np.std(knee_angles)
KNEE_STABILITY_TOL = 12

elbow_follow_score = gradual_score(final_elbow,    ELBOW_FINISH_IDEAL, ELBOW_FINISH_TOL,   4)
spine_follow_score = gradual_score(spine_variance, 0,                  SPINE_STABILITY_TOL, 3)
knee_follow_score  = gradual_score(knee_variance,  0,                  KNEE_STABILITY_TOL,  3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)

# -------- TRACE SHAPE SCORE --------
if trace_ref_lm is not None and len(trace_points) >= 5:
    trace_shape_score, trace_feedback, trace_descriptors = score_trace_shape(
        trace_points, trace_ref_lm
    )
else:
    trace_shape_score = 0
    trace_feedback    = ["Trace reference landmarks not captured"]
    trace_descriptors = {}

# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score + trace_shape_score

print("\n===== PULL SHOT — FINAL TRAINING REPORT =====")
print(f"Stance Score       : {stance_score}/10")
print(f"Execution Score    : {exec_score}/10")
print(f"Footwork Score     : {foot_score}/10")
print(f"Follow Through     : {follow_score}/10")
print(f"Trace Shape Score  : {trace_shape_score}/7")
print(f"\nTOTAL SCORE        : {total_score}/47")

if trace_descriptors:
    print("\n--- Trace Shape Details ---")
    print(f"  Peak height (body-rel)  : {trace_descriptors.get('peak_height', 'N/A')}")
    print(f"  Mean angular deviation  : {trace_descriptors.get('mean_angular_dev', 'N/A')}°")
    print(f"  Horizontal sweep (body-rel): {trace_descriptors.get('horiz_sweep', 'N/A')}")
    print(f"  Peak score  : {trace_descriptors.get('peak_score', 0)}/3")
    print(f"  Smooth score: {trace_descriptors.get('smooth_score', 0)}/2")
    print(f"  Sweep score : {trace_descriptors.get('sweep_score', 0)}/2")

if trace_feedback:
    print("\n--- Trace Feedback ---")
    for fb in trace_feedback:
        print(f"  • {fb}")

# ======= SAVE RESULT =======
import json, sys

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    result_output = {
        "shot_detected": False,
        "stance_score": 0,
        "exec_score": 0,
        "foot_score": 0,
        "follow_score": 0,
        "trace_shape_score": 0,
        "total_score": 0,
        "trace_feedback": ["Shot not detected — please play the shot clearly"],
        "trace_descriptors": {},
    }
else:
    result_output = {
        "shot_detected": True,
        "stance_score": stance_score,
        "exec_score": exec_score,
        "foot_score": foot_score,
        "follow_score": follow_score,
        "trace_shape_score": trace_shape_score,
        "total_score": total_score,
        "trace_feedback": trace_feedback,
        "trace_descriptors": trace_descriptors,
    }

# if "--output" in sys.argv:
#     idx = sys.argv.index("--output")
#     output_path = sys.argv[idx + 1]
#     with open(output_path, "w") as f:
#         json.dump(result_output, f)
#     print(f"Result saved to {output_path}")