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
VIDEO_PATH = None  # e.g., "video.mp4" to use a video file, or None to use webcam
# ==========================================

# ------------------------------------------------------------------ #
# CAMERA NOTE — STRAIGHT DRIVE uses FRONT-FACING camera (not side).  #
#                                                                      #
# The straight drive sends the bat directly down the pitch. From a    #
# side angle the bat moves into/out of the camera plane, giving near- #
# zero wrist velocity — shot detection would fail.  The front view    #
# captures the full swing arc, bilateral shoulder/hip rotation, bat   #
# alignment (wrist Y symmetry) and foot-width stability.              #
#                                                                      #
# LANDMARK POLARITY (right-handed batter facing the camera):          #
#   Batter's LEFT  (top-hand)  = MediaPipe RIGHT  (lm 12,14,16,24,26,28) #
#   Batter's RIGHT (bot-hand)  = MediaPipe LEFT   (lm 11,13,15,23,25,27) #
# ------------------------------------------------------------------ #

# -------- Angle Calculation --------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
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

# -------- Visibility Check (bilateral — front camera) --------
def is_visibility_good(lm):
    # Both shoulders, both wrists, both hips, both knees, both ankles + nose
    important_ids = [0, 11, 12, 15, 16, 23, 24, 25, 26, 27, 28]
    vis = [lm[i].visibility for i in important_ids]
    return sum(vis) / len(vis) > 0.55

# -------- Gradual Scoring --------
def gradual_score(value, ideal, tolerance, max_score):
    deviation = (value - ideal) / tolerance
    score = max_score * (1 - deviation ** 2)
    return max(0, round(score, 2))

# -------- MediaPipe Setup --------
mp_pose = mp.solutions.pose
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
    print("SHOW 👍 TO START  |  STRAIGHT DRIVE TRAINING")
    print(">>> Position yourself FACING the camera <<<")

# Use fast/adaptive timings for pre-recorded videos to prevent missing the action
delay_before_stance = 0.5 if VIDEO_PATH is not None else DELAY_BEFORE_STANCE
stance_duration     = 0.8 if VIDEO_PATH is not None else STANCE_DURATION

stance_start_time = None
follow_start_time = None

shot_detected     = False
sustained_counter = 0
prev_wrist_L      = None   # top-hand wrist (batter's left)
prev_elbow_angle  = None

# Data buffers
stance_data = []
exec_data   = []
follow_data = []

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

    # Mirror frame so it feels natural (selfie-view)
    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # -------- HAND DETECTION --------
    if VIDEO_PATH is None:
        hand_result = hands.process(rgb)

        if state == "WAITING_FOR_SIGNAL":
            if hand_result.multi_hand_landmarks:
                for hand_lm in hand_result.multi_hand_landmarks:
                    if is_thumbs_up(hand_lm):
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
            cv2.putText(frame, "Adjust Position - Face Camera Directly",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            cv2.imshow("Training Mode - STRAIGHT DRIVE", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark extraction — FRONT CAMERA, right-handed batter
        # ------------------------------------------------------------------
        head = [lm[0].x, lm[0].y]          # Nose

        # Batter's LEFT arm (top hand) — MediaPipe RIGHT side
        shoulder_L = [lm[12].x, lm[12].y]
        elbow_L    = [lm[14].x, lm[14].y]
        wrist_L    = [lm[16].x, lm[16].y]

        # Batter's RIGHT arm (bottom hand) — MediaPipe LEFT side
        shoulder_R = [lm[11].x, lm[11].y]
        elbow_R    = [lm[13].x, lm[13].y]
        wrist_R    = [lm[15].x, lm[15].y]

        # Hips & legs — both sides
        hip_L   = [lm[24].x, lm[24].y]   # Batter's left hip
        hip_R   = [lm[23].x, lm[23].y]   # Batter's right hip
        knee_L  = [lm[26].x, lm[26].y]   # Batter's left (front) knee
        knee_R  = [lm[25].x, lm[25].y]   # Batter's right (back) knee
        ankle_L = [lm[28].x, lm[28].y]   # Batter's left (front) ankle
        ankle_R = [lm[27].x, lm[27].y]   # Batter's right (back) ankle

        # ---- Angles ----
        # Top-hand elbow (drives the straight swing)
        elbow_angle = calculate_angle(shoulder_L, elbow_L, wrist_L)

        # Front knee (left leg strides down the pitch)
        knee_angle  = calculate_angle(hip_L, knee_L, ankle_L)

        # Spine — midpoint of shoulders to midpoint of hips, vs vertical ref
        mid_shoulder = [(shoulder_L[0] + shoulder_R[0]) / 2,
                        (shoulder_L[1] + shoulder_R[1]) / 2]
        mid_hip      = [(hip_L[0] + hip_R[0]) / 2,
                        (hip_L[1] + hip_R[1]) / 2]
        spine_angle  = calculate_angle(mid_shoulder, mid_hip,
                                       [mid_hip[0], mid_hip[1] - 0.1])

        # Bat alignment — both wrists should be at the same height (Y) at contact
        bat_alignment = abs(wrist_L[1] - wrist_R[1])

        # Shoulder width (used for base-width stability check)
        shoulder_width = abs(shoulder_L[0] - shoulder_R[0])

        # Hip rotation — horizontal spread of hips (opens toward bowler on drive)
        hip_rotation = abs(hip_L[0] - hip_R[0])

        # Foot base width (ankles)
        ankle_width = abs(ankle_L[0] - ankle_R[0])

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
            stance_data.append((elbow_angle, knee_angle, spine_angle, ankle_width))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE STRAIGHT DRIVE")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((
                wrist_L,        # [0] top-hand wrist position
                elbow_angle,    # [1]
                knee_angle,     # [2]
                spine_angle,    # [3]
                ankle_L,        # [4] front ankle (footwork)
                head,           # [5]
                knee_L,         # [6]
                bat_alignment,  # [7] wrist Y symmetry
                ankle_width,    # [8] foot base width
                hip_rotation,   # [9]
            ))

            if prev_wrist_L is not None and prev_elbow_angle is not None:
                wrist_vel = math.dist(prev_wrist_L, wrist_L)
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
                print("SHOT DETECTED - HOLD FOLLOW THROUGH")

            prev_wrist_L     = wrist_L
            prev_elbow_angle = elbow_angle

        # -------- FOLLOW THROUGH --------
        if state == "FOLLOW_THROUGH":
            follow_data.append((wrist_L, elbow_angle, knee_angle, spine_angle))

            if current_time - follow_start_time >= FOLLOW_THROUGH_TIME:
                break

    cv2.putText(frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Training Mode - STRAIGHT DRIVE", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# =====================================================================
# EVALUATION
# =====================================================================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# =====================================================================
# STRAIGHT DRIVE — BIOMECHANICAL TARGETS
#
# The straight drive is played to a full-length delivery on off/middle
# stump, sending the ball straight back down the ground.  Key traits:
#
#   STANCE:  Very upright spine (minimal forward lean), slight knee
#            flex, arms relaxed.  Stable foot-width base.
#
#   EXECUTION: Front foot strides STRAIGHT down the pitch.  Top-hand
#            elbow leads, bat swings in a vertical plane aligned with
#            the body.  Both wrists arrive at contact level (bat not
#            angled).  Head stays over the front knee.
#
#   FOLLOW-THROUGH: Bat wraps high over the leading shoulder toward
#            mid-off/straight region — high elbow finish.  Spine stays
#            stable; no falling to off-side.  Front knee remains flexed.
# =====================================================================

# -------- STANCE SCORE --------
stance_elbow = np.mean([d[0] for d in stance_data])
stance_knee  = np.mean([d[1] for d in stance_data])
stance_spine = np.mean([d[2] for d in stance_data])
# Foot base width — collect initial width as reference
stance_ankle_width = np.mean([d[3] for d in stance_data])

# Ideal targets
ELBOW_IDEAL = 145   # Relaxed arms — straight drive is an upright, balanced shot
KNEE_IDEAL  = 165   # Slight flex in the set position
SPINE_IDEAL = 8     # Very upright — minimal forward lean pre-shot

ELBOW_TOL = 30
KNEE_TOL  = 20
SPINE_TOL = 12

elbow_score = gradual_score(stance_elbow, ELBOW_IDEAL, ELBOW_TOL, 3)
knee_score  = gradual_score(stance_knee,  KNEE_IDEAL,  KNEE_TOL,  3)
spine_score = gradual_score(stance_spine, SPINE_IDEAL, SPINE_TOL, 4)

stance_score = round(elbow_score + knee_score + spine_score, 2)

# -------- EXECUTION SCORE --------
exec_elbow     = np.mean([d[1] for d in exec_data])
exec_spine     = np.mean([d[3] for d in exec_data])

# Bat alignment: mean wrist-Y symmetry across execution frames
bat_align_vals = [d[7] for d in exec_data]
avg_bat_align  = np.mean(bat_align_vals)

# Ideal targets
EXEC_ELBOW_IDEAL = 110   # Elbow bends through the ball, driving straight
EXEC_SPINE_IDEAL = 15    # Slight forward lean at contact
BAT_ALIGN_IDEAL  = 0.03  # Both wrists arrive level → bat hits straight

EXEC_ELBOW_TOL = 35
EXEC_SPINE_TOL = 18
BAT_ALIGN_TOL  = 0.08    # Higher deviation = bat angled / playing across the line

elbow_exec_score  = gradual_score(exec_elbow,    EXEC_ELBOW_IDEAL, EXEC_ELBOW_TOL, 3)
spine_exec_score  = gradual_score(exec_spine,    EXEC_SPINE_IDEAL, EXEC_SPINE_TOL, 3)
bat_align_score   = gradual_score(avg_bat_align, BAT_ALIGN_IDEAL,  BAT_ALIGN_TOL,  4)

exec_score = round(elbow_exec_score + spine_exec_score + bat_align_score, 2)

# -------- FOOTWORK SCORE --------
ankle_positions = [d[4] for d in exec_data]
initial_ankle   = ankle_positions[0]
final_ankle     = ankle_positions[-1]

# Forward stride (Y direction — straight down pitch when facing camera)
forward_disp = abs(final_ankle[1] - initial_ankle[1])

# Foot base width stability: should stay consistent — compare exec width to stance width
exec_ankle_widths = [d[8] for d in exec_data]
avg_exec_width    = np.mean(exec_ankle_widths)
width_delta       = abs(avg_exec_width - stance_ankle_width)   # change in base width

# Front knee minimum bend during execution
exec_knee_min = min([d[2] for d in exec_data])

# Ideal targets
IDEAL_FORWARD    = 0.14   # Good length stride directly toward the bowler
IDEAL_WIDTH_DELTA = 0.02  # Foot base should stay stable — minimal opening/closing
IDEAL_KNEE       = 112    # Front knee bends to accommodate the stride

FORWARD_TOL      = 0.10
WIDTH_DELTA_TOL  = 0.05
KNEE_TOL         = 30

forward_score      = gradual_score(forward_disp,  IDEAL_FORWARD,     FORWARD_TOL,     4)
width_stable_score = gradual_score(width_delta,    IDEAL_WIDTH_DELTA, WIDTH_DELTA_TOL, 3)
knee_foot_score    = gradual_score(exec_knee_min,  IDEAL_KNEE,        KNEE_TOL,        3)

foot_score = round(forward_score + width_stable_score + knee_foot_score, 2)

# -------- FOLLOW THROUGH SCORE --------
wrist_positions = [d[0] for d in follow_data]
elbow_angles    = [d[1] for d in follow_data]
knee_angles     = [d[2] for d in follow_data]
spine_angles    = [d[3] for d in follow_data]

# 1️⃣ Elbow Finish: high wrap-around finish — bat over leading shoulder
final_elbow = np.mean(elbow_angles[-5:]) if len(elbow_angles) >= 5 else np.mean(elbow_angles)
ELBOW_FT_IDEAL = 75    # Top-hand elbow bends sharply in high follow-through
ELBOW_FT_TOL   = 40

elbow_follow_score = gradual_score(final_elbow, ELBOW_FT_IDEAL, ELBOW_FT_TOL, 4)

# 2️⃣ Spine Stability: spine must not fall toward off-side during follow-through
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 10
spine_follow_score  = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# 3️⃣ Knee Stability: front knee stays consistently flexed — not collapsing/straightening
knee_variance      = np.std(knee_angles)
KNEE_STABILITY_TOL = 10
knee_follow_score  = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)

# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== STRAIGHT DRIVE — FINAL TRAINING REPORT =====")
print(f"Stance Score    : {stance_score}/10")
print(f"  Elbow (relaxed) : {elbow_score}/3")
print(f"  Knee (set flex) : {knee_score}/3")
print(f"  Spine (upright) : {spine_score}/4")
print()
print(f"Execution Score : {exec_score}/10")
print(f"  Elbow (lead)    : {elbow_exec_score}/3")
print(f"  Spine lean      : {spine_exec_score}/3")
print(f"  Bat alignment   : {bat_align_score}/4  (wrist symmetry — straight hit)")
print()
print(f"Footwork Score  : {foot_score}/10")
print(f"  Forward stride  : {forward_score}/4")
print(f"  Base stability  : {width_stable_score}/3")
print(f"  Knee bend       : {knee_foot_score}/3")
print()
print(f"Follow Through  : {follow_score}/10")
print(f"  Elbow finish    : {elbow_follow_score}/4")
print(f"  Spine stability : {spine_follow_score}/3")
print(f"  Knee stability  : {knee_follow_score}/3")
print()
print(f"TOTAL SCORE     : {total_score}/40")
