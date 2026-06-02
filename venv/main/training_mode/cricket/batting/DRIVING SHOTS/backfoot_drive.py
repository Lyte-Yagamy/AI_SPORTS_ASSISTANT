import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ================= CONFIG =================
SHOT_VEL_THRESHOLD = 0.015
SUSTAINED_FRAMES = 5
SHOT_WINDOW = 3
STANCE_DURATION = 2.5
FOLLOW_THROUGH_TIME = 1.5
DELAY_BEFORE_STANCE = 4  # seconds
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
    important_ids = [0, 11, 13, 15, 23, 25, 27]  # nose, shoulder, elbow, wrist, hip, knee, ankle
    vis = [lm[i].visibility for i in important_ids]
    return sum(vis) / len(vis) > 0.6

# -------- Gradual Scoring --------
def gradual_score(angle, ideal, tolerance, max_score):
    deviation = (angle - ideal) / tolerance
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
    print("SHOW 👍 TO START  |  BACKFOOT DRIVE TRAINING")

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
            cv2.imshow("Training Mode - BACKFOOT DRIVE", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark extraction
        # For the BACKFOOT DRIVE we track BOTH feet so we can measure
        # the weight transfer BACKWARD (onto the right / back foot).
        #   Front (left) side  → landmarks 11,13,15,23,25,27
        #   Back  (right) side → landmarks 12,14,16,24,26,28
        # ------------------------------------------------------------------
        head     = [lm[0].x,  lm[0].y]   # Nose

        # Front (left) side
        shoulder_f = [lm[11].x, lm[11].y]
        elbow_f    = [lm[13].x, lm[13].y]
        wrist_f    = [lm[15].x, lm[15].y]
        hip_f      = [lm[23].x, lm[23].y]
        knee_f     = [lm[25].x, lm[25].y]
        ankle_f    = [lm[27].x, lm[27].y]

        # Back (right) side — needed for backfoot weight transfer
        shoulder_b = [lm[12].x, lm[12].y]
        elbow_b    = [lm[14].x, lm[14].y]
        wrist_b    = [lm[16].x, lm[16].y]
        hip_b      = [lm[24].x, lm[24].y]
        knee_b     = [lm[26].x, lm[26].y]
        ankle_b    = [lm[28].x, lm[28].y]

        # Use front-arm angles for the bat swing (top hand drives the shot)
        elbow_angle = calculate_angle(shoulder_f, elbow_f, wrist_f)
        knee_angle  = calculate_angle(hip_b, knee_b, ankle_b)   # BACK knee is key
        spine_angle = calculate_angle(shoulder_f, hip_f, [hip_f[0], hip_f[1] - 0.1])

        # Also capture front knee for stability check
        front_knee_angle = calculate_angle(hip_f, knee_f, ankle_f)

        # Use front wrist for bat-speed trigger (same as other shots)
        wrist = wrist_f

        # Foot we track for footwork: BACK ankle (stays planted / slightly
        # rocks outward / back)
        back_ankle = ankle_b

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
            stance_data.append((elbow_angle, knee_angle, spine_angle, front_knee_angle))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE BACKFOOT DRIVE")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((wrist, elbow_angle, knee_angle, spine_angle,
                               back_ankle, head, knee_f, front_knee_angle))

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
            follow_data.append((wrist, elbow_angle, knee_angle, spine_angle))

            if current_time - follow_start_time >= FOLLOW_THROUGH_TIME:
                break

    cv2.putText(frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Training Mode - BACKFOOT DRIVE", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ================================================================
# BACKFOOT DRIVE — BIOMECHANICAL TARGETS
#
# The backfoot drive is played to a short-of-a-length / back-of-a-length
# delivery on or outside off-stump.  Key characteristics:
#
#   • Stance: balanced, slightly wider base than front-foot shots to allow
#     rapid weight transfer backward.  Back knee bent and pointing at the
#     pitch — NOT collapsing inward.
#
#   • Execution: BACK FOOT rocks and pivots — heel rises slightly, weight
#     transfers onto the ball of the back foot.  Front foot stays relatively
#     still (minimal forward displacement).  Elbow comes up and through as
#     the bat punches through the ball.  Head stays level and over the ball.
#
#   • Follow-through: Short and controlled compared to front-foot drives —
#     bat finishes in front of the body / off-side direction.  Back knee
#     stays bent throughout.  Spine stays tall — no falling back.
# ================================================================

# -------- STANCE SCORE --------
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])   # Back knee
stance_spine      = np.mean([d[2] for d in stance_data])
stance_front_knee = np.mean([d[3] for d in stance_data])   # Front knee

# Backfoot drive stance: wider base, back knee flexed, spine more upright
BACK_KNEE_IDEAL  = 145   # Back knee must be noticeably bent to load the shot
SPINE_IDEAL      = 12    # Slightly more upright spine than cover/on drive
ELBOW_IDEAL      = 140   # Relaxed arm position
FRONT_KNEE_IDEAL = 170   # Front leg mostly straight in backfoot stance

BACK_KNEE_TOL  = 20
SPINE_TOL      = 12
ELBOW_TOL      = 30
FRONT_KNEE_TOL = 15

back_knee_score  = gradual_score(stance_back_knee,  BACK_KNEE_IDEAL,  BACK_KNEE_TOL,  3)
spine_score      = gradual_score(stance_spine,      SPINE_IDEAL,      SPINE_TOL,      3)
elbow_score      = gradual_score(stance_elbow,      ELBOW_IDEAL,      ELBOW_TOL,      2)
front_knee_score = gradual_score(stance_front_knee, FRONT_KNEE_IDEAL, FRONT_KNEE_TOL, 2)

stance_score = round(back_knee_score + spine_score + elbow_score + front_knee_score, 2)

# -------- EXECUTION SCORE --------
exec_elbow = np.mean([d[1] for d in exec_data])
exec_spine = np.mean([d[3] for d in exec_data])

# Backfoot drive execution: elbow must come high and punch through,
# spine stays tall (less forward lean than front-foot drives)
EXEC_ELBOW_IDEAL = 115   # Elbow angles slightly more open — punch through the ball
EXEC_SPINE_IDEAL = 14    # Very upright — weight going back, not forward

EXEC_ELBOW_TOL = 30
EXEC_SPINE_TOL = 15

elbow_exec_score = gradual_score(exec_elbow, EXEC_ELBOW_IDEAL, EXEC_ELBOW_TOL, 3)
spine_exec_score = gradual_score(exec_spine, EXEC_SPINE_IDEAL, EXEC_SPINE_TOL, 3)

# Head stays over / behind the ball — for backfoot drive the head should
# be BEHIND or directly over the back knee (opposite of front-foot drives)
exec_heads     = [d[5]  for d in exec_data]
exec_back_feet = [d[4]  for d in exec_data]  # back ankle as reference

# We measure horizontal distance between the head and back ankle — should be small
# (head stays back, over the body's centre of gravity)
head_ankle_dist = np.mean([abs(h[0] - a[0]) for h, a in zip(exec_heads, exec_back_feet)])

IDEAL_HEAD_ANKLE_DIST = 0.08   # Head close to directly above back foot
HEAD_ANKLE_TOL        = 0.12
head_score            = gradual_score(head_ankle_dist, IDEAL_HEAD_ANKLE_DIST, HEAD_ANKLE_TOL, 4)

exec_score = round(elbow_exec_score + spine_exec_score + head_score, 2)

# -------- FOOTWORK SCORE --------
ankle_positions_back = [d[4] for d in exec_data]   # back ankle

initial_back_ankle = ankle_positions_back[0]
final_back_ankle   = ankle_positions_back[-1]

# Backfoot drive footwork:
#   • Back ankle stays PUT or rocks very slightly (minimal displacement)
#   • Back knee bends deeper as player loads the shot
#   • Front foot stays mostly grounded — no big stride forward

back_ankle_disp  = math.dist(initial_back_ankle, final_back_ankle)  # Should be SMALL
exec_back_knee   = min([d[2] for d in exec_data])   # Back knee should bend deeply

# Retrieve front knee minimum from exec_data (index 7)
exec_front_knee  = np.mean([d[7] for d in exec_data])

IDEAL_BACK_DISP  = 0.03   # Back foot barely moves — minimal displacement ideal
IDEAL_BACK_KNEE  = 120    # Back knee bends considerably as player loads
IDEAL_FRONT_KNEE = 168    # Front knee stays mostly straight

BACK_DISP_TOL   = 0.06
BACK_KNEE_TOL   = 25
FRONT_KNEE_TOL  = 15

# Low displacement = good, so we score low ankle_disp highly
back_disp_score  = gradual_score(back_ankle_disp, IDEAL_BACK_DISP,  BACK_DISP_TOL,  4)
back_knee_score  = gradual_score(exec_back_knee,  IDEAL_BACK_KNEE,  BACK_KNEE_TOL,  4)
front_knee_score = gradual_score(exec_front_knee, IDEAL_FRONT_KNEE, FRONT_KNEE_TOL, 2)

foot_score = round(back_disp_score + back_knee_score + front_knee_score, 2)

# -------- FOLLOW THROUGH SCORE --------
wrist_positions = [d[0] for d in follow_data]
elbow_angles    = [d[1] for d in follow_data]
knee_angles     = [d[2] for d in follow_data]   # back knee angles
spine_angles    = [d[3] for d in follow_data]

# 1️⃣ Elbow Finish: short, compact follow-through for backfoot drive —
#    elbow finishes in front, bat doesn't wrap all the way around
final_elbow = np.mean(elbow_angles[-5:])
ELBOW_IDEAL = 95    # More extended finish than front-foot drives (shorter swing)
ELBOW_TOL   = 40

elbow_follow_score = gradual_score(final_elbow, ELBOW_IDEAL, ELBOW_TOL, 4)

# 2️⃣ Spine Stability: must not fall back during follow-through — 
#    common error is falling away with spine on backfoot shots
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 8   # Tighter tolerance — spine falling back is a common fault
spine_follow_score  = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# 3️⃣ Back Knee Stability: knee must remain consistently bent throughout
#    follow-through — not straightening out
knee_variance      = np.std(knee_angles)
KNEE_STABILITY_TOL = 12
knee_follow_score  = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)

# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== BACKFOOT DRIVE — FINAL TRAINING REPORT =====")
print(f"Stance Score    : {stance_score}/10")
print(f"Execution Score : {exec_score}/10")
print(f"Footwork Score  : {foot_score}/10")
print(f"Follow Through  : {follow_score}/10")
print(f"\nTOTAL SCORE     : {total_score}/40")
