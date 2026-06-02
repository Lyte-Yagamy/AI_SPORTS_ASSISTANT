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
VIDEO_PATH = r'C:\Users\santo\OneDrive\Desktop\sports-assistant\venv\main\training_mode\cricket\batting\Horizontal_Bat_Shots\Steve_Smith_pull_shot_2.mp4'  # e.g., "video.mp4" to use a video file, or None to use webcam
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
    # Upper Cut has an upward follow-through — verify upper body landmarks too.
    important_ids = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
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
    print("SHOW 👍 TO START — UPPER CUT MODE")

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
            cv2.imshow("Training Mode - UPPER CUT", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark Extraction — Upper Cut
        #
        # The Upper Cut (also called the Ramp Shot) is an innovative,
        # BACKFOOT horizontal-bat shot played to a short-pitched delivery
        # on or OUTSIDE OFF-STUMP that rises steeply (around shoulder height).
        # Unlike the hook/pull which hits the ball to LEG, the upper cut
        # deliberately DEFLECTS/GUIDES the ball OVER THIRD MAN or FINE LEG
        # on the OFF side, using the pace of the ball.
        #
        # What makes the Upper Cut unique:
        #   • Ball is directed OVER THE TOP of the slip cordon (off side)
        #     NOT through the leg side like the hook/pull
        #   • Bat has an OPEN FACE (bat angled upward and outward at contact)
        #   • Wrists are SUPINATED — bottom hand rolls under the ball
        #   • The bat comes from BELOW THE BALL and guides it upward
        #   • Body FALLS / LEANS AWAY to give the bat room (this is intentional)
        #     Unlike all other shots where falling away is a fault —
        #     in the Upper Cut leaning back creates the lifting trajectory
        #   • Back foot makes a QUICK CROSS-STEP or stays planted
        #   • Bat follow-through goes UPWARD and OUTWARD (off side),
        #     NOT around the body like pull/hook
        #   • Head height is critical — stays at same level (no ducking)
        #
        # Camera: side-on.  Both sides tracked.
        #   Front (left)  landmarks: 11,13,15,23,25,27
        #   Back  (right) landmarks: 12,14,16,24,26,28
        # ------------------------------------------------------------------

        head = [lm[0].x, lm[0].y]   # Nose

        # Front (left) side
        shoulder_f = [lm[11].x, lm[11].y]
        elbow_f    = [lm[13].x, lm[13].y]
        wrist_f    = [lm[15].x, lm[15].y]
        hip_f      = [lm[23].x, lm[23].y]
        knee_f     = [lm[25].x, lm[25].y]
        ankle_f    = [lm[27].x, lm[27].y]

        # Back (right) side
        shoulder_b = [lm[12].x, lm[12].y]
        elbow_b    = [lm[14].x, lm[14].y]
        wrist_b    = [lm[16].x, lm[16].y]
        hip_b      = [lm[24].x, lm[24].y]
        knee_b     = [lm[26].x, lm[26].y]
        ankle_b    = [lm[28].x, lm[28].y]

        # ---- Key Angles for Upper Cut ----

        # Leading elbow — upper cut has a LIFTING elbow motion; elbow comes UP
        # to guide the bat face open and under the ball
        elbow_angle = calculate_angle(shoulder_f, elbow_f, wrist_f)

        # Back knee angle — back foot loads as player rocks back to create lift angle
        back_knee_angle  = calculate_angle(hip_b, knee_b, ankle_b)

        # Front knee angle — front foot may shuffle, stays fairly straight
        front_knee_angle = calculate_angle(hip_f, knee_f, ankle_f)

        # Spine angle — Upper Cut deliberately uses a slight BACKWARD LEAN
        # This is DIFFERENT from other shots: leaning back here creates the
        # upward bat trajectory. We track this lean during execution.
        spine_angle = calculate_angle(shoulder_f, hip_f, [hip_f[0], hip_f[1] - 0.1])

        # Wrist height relative to shoulder — Upper Cut wrist starts LOW then
        # travels UPWARD past shoulder through the shot (lifting arc)
        wrist_height_rel_shoulder = shoulder_f[1] - wrist_f[1]  # positive = wrist above shoulder

        # Bat trajectory direction — we check if wrist is moving UPWARD
        # (captured across frames as increasing wrist_height_rel_shoulder)

        # Shoulder tilt — for upper cut both shoulders tilt as batter leans back
        # We measure vertical difference between shoulder positions
        shoulder_tilt = shoulder_b[1] - shoulder_f[1]  # positive = front shoulder higher (lean back)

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
                elbow_angle,              # 0 — arm guard position
                back_knee_angle,          # 1 — back knee ready
                spine_angle,              # 2 — spine uprightness
                front_knee_angle,         # 3 — front knee
                wrist_height_rel_shoulder,# 4 — wrist starting position
                shoulder_tilt             # 5 — shoulder level
            ))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE UPPER CUT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((
                wrist,                    # 0 — bat speed trigger
                elbow_angle,              # 1 — leading elbow
                back_knee_angle,          # 2 — back knee
                spine_angle,              # 3 — backward lean (intentional)
                ankle_b,                  # 4 — back ankle
                head,                     # 5 — head height
                ankle_f,                  # 6 — front ankle
                front_knee_angle,         # 7 — front knee
                wrist_height_rel_shoulder,# 8 — wrist plane (travels upward)
                shoulder_tilt             # 9 — shoulder tilt (lean back marker)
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
            follow_data.append((wrist, elbow_angle, back_knee_angle, spine_angle))

            if current_time - follow_start_time >= FOLLOW_THROUGH_TIME:
                break

    cv2.putText(frame, f"STATE: {state}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("Training Mode - UPPER CUT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ================================================================
# UPPER CUT — BIOMECHANICAL TARGETS
#
# Played to a short-pitched delivery outside off-stump that rises
# to around shoulder height.  The bat is opened and the ball is
# guided/deflected UPWARD and OVER the off-side field (third man /
# vacant slip / fine leg off side).
#
#   • Stance: Upright, alert. Weight slightly back — anticipating short ball.
#
#   • Execution:
#     - Back foot stays planted or makes a slight backstep.
#     - Body LEANS BACK deliberately to create the upward trajectory.
#     - Bat approaches ball from BELOW — face opens upward.
#     - Leading elbow LIFTS to guide the wrists under the ball.
#     - Wrists travel from below-shoulder to above-shoulder height.
#     - Head stays LEVEL at ball height — no ducking or snapping away.
#     - Minimal hip rotation (unlike pull/hook) — this is a guiding shot.
#
#   • Follow-through:
#     - Bat follow-through goes UPWARD and outward to the OFF SIDE.
#     - Arms extend upward (NOT wrapping around the body like hook/pull).
#     - Back knee stays bent.
#     - Spine maintains the backward lean — no sudden realignment.
# ================================================================

# -------- STANCE SCORE --------
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])
stance_spine      = np.mean([d[2] for d in stance_data])
stance_front_knee = np.mean([d[3] for d in stance_data])

STANCE_ELBOW_IDEAL      = 145
STANCE_BACK_KNEE_IDEAL  = 158   # Slightly more bent — weight slightly back
STANCE_SPINE_IDEAL      = 8     # Upright in stance, lean comes during execution
STANCE_FRONT_KNEE_IDEAL = 163

STANCE_ELBOW_TOL      = 25
STANCE_BACK_KNEE_TOL  = 20
STANCE_SPINE_TOL      = 10
STANCE_FRONT_KNEE_TOL = 18

elbow_stance_score      = gradual_score(stance_elbow,      STANCE_ELBOW_IDEAL,      STANCE_ELBOW_TOL,      2)
back_knee_stance_score  = gradual_score(stance_back_knee,  STANCE_BACK_KNEE_IDEAL,  STANCE_BACK_KNEE_TOL,  3)
spine_stance_score      = gradual_score(stance_spine,      STANCE_SPINE_IDEAL,      STANCE_SPINE_TOL,      3)
front_knee_stance_score = gradual_score(stance_front_knee, STANCE_FRONT_KNEE_IDEAL, STANCE_FRONT_KNEE_TOL, 2)

stance_score = round(elbow_stance_score + back_knee_stance_score +
                     spine_stance_score + front_knee_stance_score, 2)


# -------- EXECUTION SCORE --------
exec_elbow = np.mean([d[1] for d in exec_data])
exec_spine = np.mean([d[3] for d in exec_data])  # backward lean during execution

# Wrist plane — measures the UPWARD LIFT of the wrist during execution.
# We compare the wrist_height_rel_shoulder at START vs END of execution.
wrist_heights = [d[8] for d in exec_data]
wrist_lift_delta = wrist_heights[-1] - wrist_heights[0]  # positive = wrist moved upward (good)

# Head stability — head must not bob up or down during execution
head_ys = [d[5][1] for d in exec_data]
head_y_variance = np.std(head_ys)  # LOW = head stays level

# Shoulder tilt — batter leans back; front shoulder rises relative to back
exec_shoulder_tilts = [d[9] for d in exec_data]
avg_shoulder_tilt   = np.mean(exec_shoulder_tilts)  # should be positive (lean back)

# Targets
EXEC_ELBOW_IDEAL           = 110   # Elbow lifts to guide the open face
EXEC_SPINE_IDEAL           = 20    # Deliberate backward lean (more than other shots)
EXEC_WRIST_LIFT_IDEAL      = 0.04  # Wrist travels noticeably upward during swing
EXEC_HEAD_STEADY_TOL       = 0.025 # Head stays at constant height
EXEC_SHOULDER_TILT_IDEAL   = 0.04  # Front shoulder rises (lean back marker)

EXEC_ELBOW_TOL         = 30
EXEC_SPINE_TOL         = 18
EXEC_WRIST_LIFT_TOL    = 0.06
EXEC_SHOULDER_TILT_TOL = 0.04

elbow_exec_score   = gradual_score(exec_elbow,        EXEC_ELBOW_IDEAL,         EXEC_ELBOW_TOL,        2)
spine_exec_score   = gradual_score(exec_spine,         EXEC_SPINE_IDEAL,         EXEC_SPINE_TOL,        3)
wrist_lift_score   = gradual_score(wrist_lift_delta,   EXEC_WRIST_LIFT_IDEAL,    EXEC_WRIST_LIFT_TOL,   3)
head_steady_score  = gradual_score(head_y_variance,    0,                        EXEC_HEAD_STEADY_TOL,  2)

exec_score = round(elbow_exec_score + spine_exec_score + wrist_lift_score + head_steady_score, 2)


# -------- FOOTWORK SCORE --------
# Upper Cut footwork:
#   1. Back ankle stays PUT or makes a very small backstep — minimal total displacement.
#   2. Back knee bends slightly to load the lean-back position.
#   3. Front foot stays grounded — no big stride (unlike sweep), no swivel (unlike pull/hook).
#   4. Both feet are relatively still — this is a GUIDING shot, not a power shot,
#      so lower-body stability is key.

ankle_b_positions = [d[4] for d in exec_data]
ankle_f_positions = [d[6] for d in exec_data]

initial_back_ankle  = ankle_b_positions[0]
final_back_ankle    = ankle_b_positions[-1]
initial_front_ankle = ankle_f_positions[0]
final_front_ankle   = ankle_f_positions[-1]

back_ankle_disp  = math.dist(initial_back_ankle, final_back_ankle)
front_ankle_disp = math.dist(initial_front_ankle, final_front_ankle)

exec_back_knee   = np.mean([d[2] for d in exec_data])   # back knee angle during execution
exec_front_knee  = np.mean([d[7] for d in exec_data])

IDEAL_BACK_ANKLE   = 0.04   # Slight backstep allowed but minimal
IDEAL_FRONT_ANKLE  = 0.03   # Front foot essentially still
IDEAL_BACK_KNEE    = 148    # Back knee moderately bent (lean back support)
IDEAL_FRONT_KNEE   = 162    # Front mostly straight — no lunge, no swivel

BACK_ANKLE_TOL   = 0.06
FRONT_ANKLE_TOL  = 0.05
BACK_KNEE_TOL    = 20
FRONT_KNEE_TOL   = 18

back_still_score  = gradual_score(back_ankle_disp,  IDEAL_BACK_ANKLE,  BACK_ANKLE_TOL,  3)
front_still_score = gradual_score(front_ankle_disp, IDEAL_FRONT_ANKLE, FRONT_ANKLE_TOL, 3)
back_knee_score   = gradual_score(exec_back_knee,   IDEAL_BACK_KNEE,   BACK_KNEE_TOL,   2)
front_knee_score  = gradual_score(exec_front_knee,  IDEAL_FRONT_KNEE,  FRONT_KNEE_TOL,  2)

foot_score = round(back_still_score + front_still_score + back_knee_score + front_knee_score, 2)


# -------- FOLLOW THROUGH SCORE --------
wrist_positions    = [d[0] for d in follow_data]
elbow_angles       = [d[1] for d in follow_data]
back_knee_angles   = [d[2] for d in follow_data]
spine_angles       = [d[3] for d in follow_data]

# 1️⃣ Elbow Finish — Upper Cut follow-through goes UPWARD not around body.
#    Arms should extend toward third man (upward / forward on off side).
#    Elbow angle is more OPEN at finish (arms more extended than hook/pull).
final_elbow = np.mean(elbow_angles[-5:])
ELBOW_FINISH_IDEAL = 120   # More extended — bat guided upward to off side
ELBOW_FINISH_TOL   = 35

elbow_follow_score = gradual_score(final_elbow, ELBOW_FINISH_IDEAL, ELBOW_FINISH_TOL, 4)

# 2️⃣ Spine Stability — maintain the backward lean through follow-through.
#    Snapping upright immediately = mistimed shot, breaks the guiding arc.
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 10   # Some lean can reduce naturally — moderate tolerance

spine_follow_score = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# 3️⃣ Back Knee Consistency — must stay bent throughout.
knee_variance      = np.std(back_knee_angles)
KNEE_STABILITY_TOL = 12

knee_follow_score = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)


# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== UPPER CUT — FINAL TRAINING REPORT =====")
print(f"Stance Score    : {stance_score}/10")
print(f"Execution Score : {exec_score}/10")
print(f"Footwork Score  : {foot_score}/10")
print(f"Follow Through  : {follow_score}/10")
print(f"\nTOTAL SCORE     : {total_score}/40")
