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
VIDEO_PATH = r'C:\Users\santo\OneDrive\Desktop\sports-assistant\venv\main\training_mode\cricket\batting\Horizontal_Bat_Shots\Steve_Smith_pull_shot_2.mp4' # e.g., "video.mp4" to use a video file, or None to use webcam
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
    # Sweep is a front-foot shot; side-on camera captures front side well.
    important_ids = [0, 11, 13, 15, 23, 25, 27, 12, 24, 26, 28]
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
    print("SHOW 👍 TO START — SWEEP SHOT MODE")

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
            cv2.imshow("Training Mode - SWEEP SHOT", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark Extraction — Sweep Shot
        #
        # The Sweep Shot is a FRONT-FOOT horizontal-bat shot played
        # to a FULL-LENGTH delivery on or outside LEG-STUMP, typically
        # against spin bowling.  The batter KNEELS DOWN onto the front
        # knee and sweeps the ball through the square-leg / mid-wicket region.
        #
        # What makes the Sweep uniquely different:
        #   • It is the ONLY major horizontal bat shot played off the FRONT FOOT
        #   • The front knee TOUCHES or NEARLY TOUCHES the ground (lunge)
        #   • Bat swings in a LOW, HORIZONTAL arc at knee/ankle height
        #   • Head must be OVER THE BALL — crucial to keep the ball down
        #   • Front foot steps across the crease (down the pitch / across)
        #   • Back foot stays planted as pivot/balance point
        #   • Front knee bend is the DEEPEST of all horizontal bat shots
        #   • Wrists are LOW — the bat connects at or below knee height
        #
        # Camera: side-on, but slightly front angle also works.
        #   Front (left)  landmarks: 11,13,15,23,25,27
        #   Back  (right) landmarks: 12,14,16,24,26,28
        # ------------------------------------------------------------------

        head = [lm[0].x, lm[0].y]   # Nose

        # Front (left) side — DOMINANT SIDE for sweep (front knee lunge)
        shoulder_f = [lm[11].x, lm[11].y]
        elbow_f    = [lm[13].x, lm[13].y]
        wrist_f    = [lm[15].x, lm[15].y]
        hip_f      = [lm[23].x, lm[23].y]
        knee_f     = [lm[25].x, lm[25].y]
        ankle_f    = [lm[27].x, lm[27].y]

        # Back (right) side — balance pivot
        shoulder_b = [lm[12].x, lm[12].y]
        elbow_b    = [lm[14].x, lm[14].y]
        hip_b      = [lm[24].x, lm[24].y]
        knee_b     = [lm[26].x, lm[26].y]
        ankle_b    = [lm[28].x, lm[28].y]

        # ---- Key Angles for Sweep Shot ----

        # Leading (front) elbow — should stay reasonably high even in low swing
        elbow_angle = calculate_angle(shoulder_f, elbow_f, wrist_f)

        # Front knee angle — CRITICAL; should be VERY ACUTE (deep lunge)
        front_knee_angle = calculate_angle(hip_f, knee_f, ankle_f)

        # Back knee angle — back leg stays mostly straight (planted pivot)
        back_knee_angle  = calculate_angle(hip_b, knee_b, ankle_b)

        # Spine angle — batter leans forward significantly during sweep
        # (more forward lean than all other horizontal bat shots)
        spine_angle = calculate_angle(shoulder_f, hip_f, [hip_f[0], hip_f[1] - 0.1])

        # Head relative to front knee — head should be OVER / AHEAD of front knee
        # In image coords: head X close to / in front of knee X
        head_knee_fwd_dist = knee_f[0] - head[0]  # positive = head ahead of knee (good)

        # Wrist height relative to hip — sweep bat connects BELOW HIP height
        # Smaller (more negative) = wrist lower = flatter sweep bat path
        wrist_height_rel_hip = hip_f[1] - wrist_f[1]  # negative means wrist is below hip

        # Use front wrist as shot-speed trigger
        wrist = wrist_f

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
                elbow_angle,        # 0 — elbow (relaxed guard)
                back_knee_angle,    # 1 — back knee (mostly straight in stance)
                spine_angle,        # 2 — spine forward lean
                front_knee_angle,   # 3 — front knee (slight pre-flex)
                head_knee_fwd_dist, # 4 — head over / ahead of front knee
                wrist_height_rel_hip# 5 — wrist height
            ))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE SWEEP SHOT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((
                wrist,              # 0 — bat speed trigger
                elbow_angle,        # 1 — elbow
                back_knee_angle,    # 2 — back knee (balance)
                spine_angle,        # 3 — forward lean depth
                ankle_b,            # 4 — back ankle (pivot anchor)
                head,               # 5 — head position
                ankle_f,            # 6 — front ankle (stride forward)
                front_knee_angle,   # 7 — front knee LUNGE (key metric)
                head_knee_fwd_dist, # 8 — head ahead of knee
                wrist_height_rel_hip# 9 — wrist/bat height (should be LOW)
            ))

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
                print("SHOT DETECTED - HOLD FOLLOW THROUGH")

            prev_wrist       = wrist
            prev_elbow_angle = elbow_angle

        # -------- FOLLOW THROUGH --------
        if state == "FOLLOW_THROUGH":
            follow_data.append((wrist, elbow_angle, front_knee_angle, spine_angle))

            if current_time - follow_start_time >= FOLLOW_THROUGH_TIME:
                break

    cv2.putText(frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Training Mode - SWEEP SHOT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ================================================================
# SWEEP SHOT — BIOMECHANICAL TARGETS
#
# Played against spin bowling to a full-pitched delivery on or
# outside leg-stump.  The batter lunges forward, front knee deep,
# and sweeps the ball through square-leg / mid-wicket.
#
#   • Stance: Upright, normal guard.  Slightly open stance.
#
#   • Execution:
#     - Front foot STRIDES ACROSS the crease (toward leg stump).
#     - Front knee bends VERY DEEPLY — almost to the ground.
#     - Back leg stays planted and mostly straight as a balance pivot.
#     - Bat comes through LOW and HORIZONTAL — below the waistline.
#     - Head MUST BE OVER THE BALL — leads the movement.
#     - Forward spine lean is GREATER than any other horizontal bat shot.
#     - Front elbow stays reasonably high to guide the horizontal plane.
#
#   • Follow-through:
#     - Bat finishes high on the leg side as the wrists turn over.
#     - Front knee stays deeply bent — do NOT straighten up early.
#     - Spine leans forward throughout — no snapping upright.
# ================================================================

# -------- STANCE SCORE --------
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])
stance_spine      = np.mean([d[2] for d in stance_data])
stance_front_knee = np.mean([d[3] for d in stance_data])

STANCE_ELBOW_IDEAL      = 145
STANCE_BACK_KNEE_IDEAL  = 168   # Back leg mostly straight in sweep stance
STANCE_SPINE_IDEAL      = 12
STANCE_FRONT_KNEE_IDEAL = 162   # Slight pre-flex before the lunge

STANCE_ELBOW_TOL      = 25
STANCE_BACK_KNEE_TOL  = 15
STANCE_SPINE_TOL      = 12
STANCE_FRONT_KNEE_TOL = 18

elbow_stance_score      = gradual_score(stance_elbow,      STANCE_ELBOW_IDEAL,      STANCE_ELBOW_TOL,      2)
back_knee_stance_score  = gradual_score(stance_back_knee,  STANCE_BACK_KNEE_IDEAL,  STANCE_BACK_KNEE_TOL,  2)
spine_stance_score      = gradual_score(stance_spine,      STANCE_SPINE_IDEAL,      STANCE_SPINE_TOL,      3)
front_knee_stance_score = gradual_score(stance_front_knee, STANCE_FRONT_KNEE_IDEAL, STANCE_FRONT_KNEE_TOL, 3)

stance_score = round(elbow_stance_score + back_knee_stance_score +
                     spine_stance_score + front_knee_stance_score, 2)


# -------- EXECUTION SCORE --------
exec_elbow = np.mean([d[1] for d in exec_data])
exec_spine = np.mean([d[3] for d in exec_data])

# Front knee lunge depth — THE most important metric for the sweep
exec_front_knee = min([d[7] for d in exec_data])  # minimum = deepest lunge

# Head over knee — head must be over / ahead of front knee
exec_head_knee_dists = [d[8] for d in exec_data]
avg_head_knee_fwd = np.mean(exec_head_knee_dists)  # positive = head ahead (good)

# Wrist height — bat must come through LOW (wrist below hip line)
exec_wrist_heights = [d[9] for d in exec_data]
avg_wrist_height   = np.mean(exec_wrist_heights)   # negative = wrist below hip (good)

# Targets
EXEC_ELBOW_IDEAL      = 110   # Elbow reasonably high to guide the flat bat
EXEC_SPINE_IDEAL      = 30    # More forward lean than any other shot
EXEC_FRONT_KNEE_IDEAL = 90    # Very deep lunge — ideal is ~90 degrees
EXEC_HEAD_KNEE_IDEAL  = 0.02  # Head slightly ahead of front knee
EXEC_WRIST_LOW_IDEAL  = -0.05 # Wrist is BELOW hip (negative = below)

EXEC_ELBOW_TOL      = 30
EXEC_SPINE_TOL      = 20
EXEC_FRONT_KNEE_TOL = 30
EXEC_HEAD_KNEE_TOL  = 0.08
EXEC_WRIST_LOW_TOL  = 0.06

elbow_exec_score  = gradual_score(exec_elbow,       EXEC_ELBOW_IDEAL,      EXEC_ELBOW_TOL,      2)
spine_exec_score  = gradual_score(exec_spine,        EXEC_SPINE_IDEAL,      EXEC_SPINE_TOL,      2)
lunge_score       = gradual_score(exec_front_knee,   EXEC_FRONT_KNEE_IDEAL, EXEC_FRONT_KNEE_TOL, 4)
head_over_score   = gradual_score(avg_head_knee_fwd, EXEC_HEAD_KNEE_IDEAL,  EXEC_HEAD_KNEE_TOL,  2)

exec_score = round(elbow_exec_score + spine_exec_score + lunge_score + head_over_score, 2)


# -------- FOOTWORK SCORE --------
# Sweep footwork:
#   1. Front foot STRIDES ACROSS (x-displacement = forward/lateral stride)
#   2. Front knee lunges to create maximum depth
#   3. Back foot stays PLANTED — minimal back ankle displacement
#   4. Back leg stays mostly straight (balance pivot)

ankle_b_positions = [d[4] for d in exec_data]
ankle_f_positions = [d[6] for d in exec_data]

initial_back_ankle  = ankle_b_positions[0]
final_back_ankle    = ankle_b_positions[-1]
initial_front_ankle = ankle_f_positions[0]
final_front_ankle   = ankle_f_positions[-1]

back_ankle_disp  = math.dist(initial_back_ankle, final_back_ankle)     # must be small
front_ankle_disp = math.dist(initial_front_ankle, final_front_ankle)   # should be LARGE (big stride)

exec_back_knee_mean  = np.mean([d[2] for d in exec_data])   # back knee stays mostly straight

IDEAL_BACK_ANKLE   = 0.03   # Back foot stays planted
IDEAL_FRONT_STRIDE = 0.18   # Big stride forward for the sweep (opposite to backfoot shots)
IDEAL_BACK_KNEE    = 165    # Back leg stays mostly straight

BACK_ANKLE_TOL   = 0.05
FRONT_STRIDE_TOL = 0.08
BACK_KNEE_TOL    = 15

back_anchor_score  = gradual_score(back_ankle_disp,      IDEAL_BACK_ANKLE,   BACK_ANKLE_TOL,   3)
front_stride_score = gradual_score(front_ankle_disp,     IDEAL_FRONT_STRIDE, FRONT_STRIDE_TOL, 4)
back_knee_score    = gradual_score(exec_back_knee_mean,  IDEAL_BACK_KNEE,    BACK_KNEE_TOL,    3)

foot_score = round(back_anchor_score + front_stride_score + back_knee_score, 2)


# -------- FOLLOW THROUGH SCORE --------
elbow_angles       = [d[1] for d in follow_data]
front_knee_angles  = [d[2] for d in follow_data]   # front knee angles in follow-through
spine_angles       = [d[3] for d in follow_data]

# Elbow — bat sweeps upward through leg side, arms extend
final_elbow = np.mean(elbow_angles[-5:])
ELBOW_FINISH_IDEAL = 85    # Arms extend as bat sweeps up through leg side
ELBOW_FINISH_TOL   = 35

elbow_follow_score = gradual_score(final_elbow, ELBOW_FINISH_IDEAL, ELBOW_FINISH_TOL, 4)

# Spine — must stay FORWARD (not snap upright during follow-through)
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 10   # Allow some motion but no major upright correction

spine_follow_score = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# Front knee — must stay BENT deep throughout (premature straightening = bad)
front_knee_variance = np.std(front_knee_angles)
KNEE_STABILITY_TOL  = 15   # Some allowed as batter recovers balance

knee_follow_score = gradual_score(front_knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)


# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== SWEEP SHOT — FINAL TRAINING REPORT =====")
print(f"Stance Score    : {stance_score}/10")
print(f"Execution Score : {exec_score}/10")
print(f"Footwork Score  : {foot_score}/10")
print(f"Follow Through  : {follow_score}/10")
print(f"\nTOTAL SCORE     : {total_score}/40")
