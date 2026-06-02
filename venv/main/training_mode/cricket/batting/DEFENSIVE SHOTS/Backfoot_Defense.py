import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ================= CONFIG =================
# Backfoot defense is even more controlled than forward defense:
# - No aggressive stride, weight rocks BACKWARD
# - Very soft hands — bat barely moves through contact
SHOT_VEL_THRESHOLD = 0.006   # Very low — this is the softest, most compact defensive shot
SUSTAINED_FRAMES   = 4       # Consistent with forward defense
SHOT_WINDOW        = 3
STANCE_DURATION    = 2.5
FOLLOW_THROUGH_TIME = 1.0    # Minimal — bat stops almost dead at contact
DELAY_BEFORE_STANCE = 4      # seconds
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
# For backfoot defense we need both front AND back side visible
def is_visibility_good(lm):
    # Front side + back side key landmarks
    important_ids = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    vis = [lm[i].visibility for i in important_ids]
    return sum(vis) / len(vis) > 0.55  # Slightly relaxed — side-on view of backfoot shots

# -------- Gradual Scoring --------
def gradual_score(value, ideal, tolerance, max_score):
    deviation = (value - ideal) / tolerance
    score     = max_score * (1 - deviation**2)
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
    print("SHOW 👍 TO START — BACKFOOT DEFENSE MODE")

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

        # Visibility guard
        if not is_visibility_good(lm):
            cv2.putText(frame, "Adjust Position - Low Visibility",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("Training Mode - Backfoot Defense", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ================================================================
        # LANDMARK ASSIGNMENTS
        # Right-handed batter:
        #   Front side (LEFT body)  → lm[11,13,15,23,25,27]
        #   Back  side (RIGHT body) → lm[12,14,16,24,26,28]
        #
        # KEY DIFFERENCE from Forward Defense:
        #   We primarily track the BACK FOOT (right ankle = lm[28])
        #   and BACK KNEE (lm[26]) because weight transfers BACKWARD.
        #   The front arm (left) still guides the bat, so elbow = lm[13].
        # ================================================================

        head = [lm[0].x,  lm[0].y]    # Nose

        # Front arm (left) — bat guidance
        front_shoulder = [lm[11].x, lm[11].y]
        front_elbow    = [lm[13].x, lm[13].y]
        front_wrist    = [lm[15].x, lm[15].y]

        # Back/pivot side (right) — weight-bearing foot & knee
        back_shoulder  = [lm[12].x, lm[12].y]
        back_hip       = [lm[24].x, lm[24].y]
        back_knee      = [lm[26].x, lm[26].y]
        back_ankle     = [lm[28].x, lm[28].y]  # KEY: back foot tracks backward movement

        # Front foot (for comparison)
        front_hip      = [lm[23].x, lm[23].y]
        front_knee     = [lm[25].x, lm[25].y]
        front_ankle    = [lm[27].x, lm[27].y]

        # ---- Core angles ----
        # Elbow angle: front arm guiding bat
        elbow_angle     = calculate_angle(front_shoulder, front_elbow, front_wrist)

        # Back knee angle: tells us how much the batter has "sat back"
        back_knee_angle = calculate_angle(back_hip, back_knee, back_ankle)

        # Spine angle: using back shoulder → back hip → vertical reference
        spine_angle     = calculate_angle(back_shoulder, back_hip, [back_hip[0], back_hip[1] - 0.1])

        # -------- DELAY BEFORE STANCE --------
        if state == "DELAY_BEFORE_STANCE":
            if current_time - delay_start_time >= delay_before_stance:
                state             = "CHECK_STANCE"
                stance_start_time = current_time
                stance_data.clear()
                print("STARTING STANCE CAPTURE")

        # -------- STANCE PHASE --------
        if state == "CHECK_STANCE":
            stance_data.append((elbow_angle, back_knee_angle, spine_angle))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY SHOT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            # Store: wrist, elbow_angle, back_knee_angle, spine_angle,
            #        back_ankle (footwork), head, back_knee (alignment)
            exec_data.append((front_wrist, elbow_angle, back_knee_angle,
                              spine_angle, back_ankle, head, back_knee))

            if prev_wrist is not None and prev_elbow_angle is not None:
                wrist_vel = math.dist(prev_wrist, front_wrist)
                elbow_vel = abs(elbow_angle - prev_elbow_angle)
            else:
                wrist_vel = 0
                elbow_vel = 0

            # Even lower threshold — backfoot defense barely moves
            if wrist_vel > SHOT_VEL_THRESHOLD or elbow_vel > 4:
                sustained_counter += 1
            else:
                sustained_counter = 0

            if sustained_counter >= SUSTAINED_FRAMES:
                shot_detected     = True
                follow_start_time = current_time
                state             = "FOLLOW_THROUGH"
                print("SHOT DETECTED - HOLD FOLLOW THROUGH")

            prev_wrist       = front_wrist
            prev_elbow_angle = elbow_angle

        # -------- FOLLOW THROUGH --------
        if state == "FOLLOW_THROUGH":
            follow_data.append((front_wrist, elbow_angle, back_knee_angle, spine_angle))

            if current_time - follow_start_time >= FOLLOW_THROUGH_TIME:
                break

    cv2.putText(frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Training Mode - Backfoot Defense", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ======================================================
# 1. STANCE PHASE SCORING
# ======================================================
#
# Backfoot Defense Stance Bio-mechanics:
#   - Elbow: ~145° — arms relaxed, bat hanging naturally near back thigh
#   - Back Knee: ~165° — standing upright on back foot, weight slightly back
#   - Spine: ~5°   — very upright; this is a SHORTER BALL so batter stands tall
#                     to watch it off the pitch
#
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])
stance_spine      = np.mean([d[2] for d in stance_data])

STANCE_ELBOW_IDEAL     = 145  # Relaxed hang — bat close to body
STANCE_BACK_KNEE_IDEAL = 165  # Near-straight; weight balanced before rocking back
STANCE_SPINE_IDEAL     = 5    # Upright — back foot player stands taller to read length

STANCE_ELBOW_TOL     = 25
STANCE_BACK_KNEE_TOL = 15
STANCE_SPINE_TOL     = 10

elbow_stance_score     = gradual_score(stance_elbow,     STANCE_ELBOW_IDEAL,     STANCE_ELBOW_TOL,     4)
back_knee_stance_score = gradual_score(stance_back_knee, STANCE_BACK_KNEE_IDEAL, STANCE_BACK_KNEE_TOL, 3)
spine_stance_score     = gradual_score(stance_spine,     STANCE_SPINE_IDEAL,     STANCE_SPINE_TOL,     3)

stance_score = round(elbow_stance_score + back_knee_stance_score + spine_stance_score, 2)

# ======================================================
# 2. EXECUTION PHASE SCORING
# ======================================================
#
# Backfoot Defense Execution Bio-mechanics:
#   - Elbow: ~95° — elbow VERY HIGH and close to body; bat guided straight down
#     (even higher elbow than forward defense — batter is taller, bat comes
#      down more steeply on a shorter ball)
#   - Spine: ~3–5° — batter stands almost perfectly upright or even leans back
#     slightly to play the ball under their eyes
#   - Head over BACK knee: Unlike forward defense (head over front knee),
#     backfoot players keep head aligned with the back knee, confirming
#     weight has stayed back and ball is played close to the body
#
exec_elbow = np.mean([d[1] for d in exec_data])
exec_spine = np.mean([d[3] for d in exec_data])

EXEC_ELBOW_IDEAL = 95   # High elbow, steep bat angle to handle the shorter delivery
EXEC_SPINE_IDEAL = 4    # Batter stands TALL — near-vertical spine

EXEC_ELBOW_TOL = 20     # Tighter tolerance — sloppy elbow = bat not straight
EXEC_SPINE_TOL = 12

elbow_exec_score = gradual_score(exec_elbow, EXEC_ELBOW_IDEAL, EXEC_ELBOW_TOL, 3)
spine_exec_score = gradual_score(exec_spine, EXEC_SPINE_IDEAL, EXEC_SPINE_TOL, 3)

# Head over BACK knee — confirms weight is back, ball played under eyes
exec_heads      = [d[5] for d in exec_data]
exec_back_knees = [d[6] for d in exec_data]
head_backknee_dist = np.mean([abs(h[0] - k[0]) for h, k in zip(exec_heads, exec_back_knees)])

IDEAL_HEAD_BACKKNEE_DIST = 0.04  # Head close to but not directly over back knee
HEAD_BACKKNEE_TOL        = 0.07

head_score = gradual_score(head_backknee_dist, IDEAL_HEAD_BACKKNEE_DIST, HEAD_BACKKNEE_TOL, 4)

exec_score = round(elbow_exec_score + spine_exec_score + head_score, 2)

# ======================================================
# 3. FOOTWORK SCORE
# ======================================================
#
# Backfoot Defense Footwork Bio-mechanics:
#   - Back foot movement: batter ROCKS BACKWARD — back ankle moves rearward
#     Ideal backward displacement: ~0.06 (subtle pivot, not a big step)
#     NOTE: "backward" = INCREASING x in normalised coords (right in frame)
#           We measure absolute displacement since camera orientation varies
#   - Back knee bend: ~120° — batter "sits" on back foot, getting low to
#     play the rising ball safely. DEEPER than forward defense (135°) because
#     the ball is bouncing up, so batter must sink to play it down
#
ankle_positions = [d[4] for d in exec_data]

initial_back_ankle = ankle_positions[0]
final_back_ankle   = ankle_positions[-1]

# Backward displacement (back foot rocks back = X displacement)
backward_disp = abs(final_back_ankle[0] - initial_back_ankle[0])

# Minimum back knee angle during execution — captures the deepest "sit back"
exec_back_knee_min = min([d[2] for d in exec_data])

IDEAL_BACKWARD = 0.06   # Compact backward rock — not a large step
IDEAL_BACK_KNEE = 120   # Deeper bend than forward defense — batter "sits" on back leg

BACKWARD_TOL    = 0.05
BACK_KNEE_TOL   = 25

backward_score  = gradual_score(backward_disp,      IDEAL_BACKWARD,  BACKWARD_TOL,   5)
back_knee_score = gradual_score(exec_back_knee_min, IDEAL_BACK_KNEE, BACK_KNEE_TOL,  5)

foot_score = round(backward_score + back_knee_score, 2)

# ======================================================
# 4. FOLLOW THROUGH SCORE
# ======================================================
#
# Backfoot Defense Follow-Through Bio-mechanics:
#   - Elbow Finish: ~140° — bat barely moves after contact; nearly dead stop
#     (softest finish of ALL defensive/attacking shots — absorbing a short ball)
#   - Spine Stability: near-zero variance — upright batter MUST NOT sway
#     backward or collapse after playing; tight tolerance (6°)
#   - Knee Stability: back knee should hold firm — not wobble or buckle
#
wrist_positions = [d[0] for d in follow_data]
elbow_angles    = [d[1] for d in follow_data]
knee_angles     = [d[2] for d in follow_data]
spine_angles    = [d[3] for d in follow_data]

# ---- 1️⃣ Elbow Finish — bat almost stops at contact ----
final_elbow        = np.mean(elbow_angles[-5:])
ELBOW_FINISH_IDEAL = 140  # Near-full stop: minimal bat travel past contact
ELBOW_FINISH_TOL   = 25

elbow_follow_score = gradual_score(final_elbow, ELBOW_FINISH_IDEAL, ELBOW_FINISH_TOL, 4)

# ---- 2️⃣ Spine Stability — no sway on a back foot shot ----
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 6   # Tightest of all shots — back foot player must be still

spine_follow_score  = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# ---- 3️⃣ Back Knee Stability — holds the "sit-back" position ----
knee_variance       = np.std(knee_angles)
KNEE_STABILITY_TOL  = 7

knee_follow_score   = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)

# ======================================================
# TOTAL SCORING
# ======================================================

total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== BACKFOOT DEFENSE — TRAINING REPORT =====")
print(f"Stance Score:         {stance_score}/10")
print(f"Execution Score:      {exec_score}/10")
print(f"Footwork Score:       {foot_score}/10")
print(f"Follow Through Score: {follow_score}/10")
print(f"\nTOTAL SCORE:          {total_score}/40")
