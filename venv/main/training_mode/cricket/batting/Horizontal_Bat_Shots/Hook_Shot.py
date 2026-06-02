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
    # Hook Shot is side-on — both sides needed.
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
    print("SHOW 👍 TO START — HOOK SHOT MODE")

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
            cv2.imshow("Training Mode - HOOK SHOT", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark Extraction — Hook Shot
        #
        # The Hook Shot is the MOST aggressive backfoot horizontal bat shot.
        # It is played to a VERY SHORT, HEAD-HIGH or SHOULDER-HIGH delivery
        # on or outside LEG-stump.  The batter ROLLS ONTO THE BACK FOOT,
        # moves INSIDE THE LINE, and hooks the ball around/behind square leg.
        #
        # What makes Hook different from the Pull:
        #   • Ball is HIGHER — head height or above (vs hip/chest for pull)
        #   • Bat swing is MORE VERTICAL / ROLLED — the bat face must roll
        #     over the ball to keep it down (top hand rolls aggressively)
        #   • The batter may SWAY backward / lean away slightly (defensive
        #     hook) or stay upright (attacking hook) — elite technique stays tall
        #   • BOTH FEET come off the ground in a full attacking hook
        #     (weight shifts violently onto back foot, front foot may lift)
        #   • Head position is the most critical factor — pulling away from
        #     the line of the ball leads to top-edges and danger
        #   • Wrists ROLL OVER the ball aggressively to keep it down
        #
        # Camera: strict side-on.  Both sides tracked.
        #   Front (left)  landmarks: 11,13,15,23,25,27
        #   Back  (right) landmarks: 12,14,16,24,26,28
        # ------------------------------------------------------------------

        head = [lm[0].x, lm[0].y]   # Nose

        # Front (left) side — top hand / leading arm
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

        # ---- Key Angles for Hook Shot ----

        # Leading (front) arm elbow — hooks HIGH, bat comes from above shoulder plane
        elbow_angle = calculate_angle(shoulder_f, elbow_f, wrist_f)

        # Back knee — bends as player loads onto back foot
        back_knee_angle  = calculate_angle(hip_b, knee_b, ankle_b)

        # Front knee — may lift off ground / pivot; measured for swivel quality
        front_knee_angle = calculate_angle(hip_f, knee_f, ankle_f)

        # Spine angle — ideally upright; leaning back = top-edge danger
        spine_angle = calculate_angle(shoulder_f, hip_f, [hip_f[0], hip_f[1] - 0.1])

        # Wrist height relative to shoulder — hook shot has wrists ABOVE shoulder
        # during the swing (high bat plane).  Use front wrist Y vs shoulder Y.
        # In image coords, SMALLER Y = HIGHER on screen.
        wrist_height_rel_shoulder = shoulder_f[1] - wrist_f[1]  # positive = wrist higher than shoulder

        # Shoulder tilt — back shoulder rises as back elbow comes high for the hook
        shoulder_height_diff = abs(shoulder_f[1] - shoulder_b[1])

        # Hip rotation proxy (how open hips are)
        hip_rotation_x = abs(hip_f[0] - hip_b[0])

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
                elbow_angle,              # 0 — arm position
                back_knee_angle,          # 1 — back knee flex
                spine_angle,              # 2 — spine uprightness
                front_knee_angle,         # 3 — front knee
                hip_rotation_x,           # 4 — hip width
                wrist_height_rel_shoulder # 5 — wrist relative height
            ))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE HOOK SHOT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((
                wrist,                    # 0 — bat speed trigger
                elbow_angle,              # 1 — leading elbow angle
                back_knee_angle,          # 2 — back knee
                spine_angle,              # 3 — spine stability
                ankle_b,                  # 4 — back ankle
                head,                     # 5 — head position
                ankle_f,                  # 6 — front ankle
                front_knee_angle,         # 7 — front knee swivel
                hip_rotation_x,           # 8 — hip rotation
                wrist_height_rel_shoulder,# 9 — wrist plane (must be HIGH)
                shoulder_height_diff      # 10 — shoulder tilt (back elbow high)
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
    cv2.imshow("Training Mode - HOOK SHOT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ================================================================
# HOOK SHOT — BIOMECHANICAL TARGETS
#
# Played to a very short, head-high or shoulder-high delivery on
# or outside leg-stump.  The batter moves INSIDE the line and
# hooks the ball fine/behind square on the leg side.
#
#   • Stance: Upright, slightly open stance. Wide base. Both knees
#     lightly flexed. Weight centred — must move backward quickly.
#
#   • Execution:
#     - Back foot plants firmly as anchor; weight transfers fully.
#     - Front foot pivots / swivels inward (or lifts off the ground
#       in an attacking hook).
#     - Bat comes from ABOVE SHOULDER PLANE — wrists must remain
#       at or above shoulder height during contact.
#     - Wrists ROLL OVER the ball — bat face closes through impact.
#     - Back elbow comes VERY HIGH (higher than the Pull Shot).
#     - Head stays LEVEL and INSIDE the line — not pulling away.
#     - Hips and shoulders rotate aggressively.
#
#   • Follow-through:
#     - Bat wraps all the way around behind the head / over the
#       front shoulder from a HIGH plane.
#     - Spine must stay tall — falling back = top-edge risk.
#     - Back knee stays bent throughout.
# ================================================================

# -------- STANCE SCORE --------
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])
stance_spine      = np.mean([d[2] for d in stance_data])
stance_front_knee = np.mean([d[3] for d in stance_data])
stance_hip_w      = np.mean([d[4] for d in stance_data])

STANCE_ELBOW_IDEAL      = 145
STANCE_BACK_KNEE_IDEAL  = 152
STANCE_SPINE_IDEAL      = 8     # Very upright — hook is aggressive
STANCE_FRONT_KNEE_IDEAL = 155
STANCE_HIP_W_IDEAL      = 0.18

STANCE_ELBOW_TOL      = 25
STANCE_BACK_KNEE_TOL  = 20
STANCE_SPINE_TOL      = 10
STANCE_FRONT_KNEE_TOL = 20
STANCE_HIP_W_TOL      = 0.08

elbow_stance_score      = gradual_score(stance_elbow,      STANCE_ELBOW_IDEAL,      STANCE_ELBOW_TOL,      2)
back_knee_stance_score  = gradual_score(stance_back_knee,  STANCE_BACK_KNEE_IDEAL,  STANCE_BACK_KNEE_TOL,  2)
spine_stance_score      = gradual_score(stance_spine,      STANCE_SPINE_IDEAL,      STANCE_SPINE_TOL,      3)
front_knee_stance_score = gradual_score(stance_front_knee, STANCE_FRONT_KNEE_IDEAL, STANCE_FRONT_KNEE_TOL, 2)
hip_w_stance_score      = gradual_score(stance_hip_w,      STANCE_HIP_W_IDEAL,      STANCE_HIP_W_TOL,      1)

stance_score = round(elbow_stance_score + back_knee_stance_score + spine_stance_score +
                     front_knee_stance_score + hip_w_stance_score, 2)


# -------- EXECUTION SCORE --------
exec_elbow = np.mean([d[1] for d in exec_data])
exec_spine = np.mean([d[3] for d in exec_data])

# Wrist plane — CRITICAL for hook shot: wrists must stay at/above shoulder level
exec_wrist_heights = [d[9] for d in exec_data]
avg_wrist_height_rel = np.mean(exec_wrist_heights)   # should be >= 0 (wrist at shoulder or above)

# Hip rotation delta
hip_xs = [d[8] for d in exec_data]
hip_rotation_delta = hip_xs[0] - hip_xs[-1]   # positive = hips opened up

# Head position — horizontal distance from back ankle (stay inside the line)
exec_heads     = [d[5] for d in exec_data]
exec_back_feet = [d[4] for d in exec_data]
head_ankle_dist = np.mean([abs(h[0] - a[0]) for h, a in zip(exec_heads, exec_back_feet)])

# Shoulder tilt (back elbow high marker)
exec_shoulder_diffs = [d[10] for d in exec_data]
exec_shoulder_tilt  = np.mean(exec_shoulder_diffs)

# Targets
EXEC_ELBOW_IDEAL         = 90    # Elbow tight to body then extends into the hook
EXEC_SPINE_IDEAL         = 8     # Very upright throughout
EXEC_WRIST_HEIGHT_IDEAL  = 0.03  # Wrist at or above shoulder line (positive = above)
EXEC_HIP_ROT_IDEAL       = 0.05  # Hips rotating through
EXEC_HEAD_ANKLE_IDEAL    = 0.07  # Head stays over the body

EXEC_ELBOW_TOL        = 35
EXEC_SPINE_TOL        = 12
EXEC_WRIST_HEIGHT_TOL = 0.05
EXEC_HIP_ROT_TOL      = 0.07
EXEC_HEAD_ANKLE_TOL   = 0.10

elbow_exec_score   = gradual_score(exec_elbow,          EXEC_ELBOW_IDEAL,        EXEC_ELBOW_TOL,        2)
spine_exec_score   = gradual_score(exec_spine,          EXEC_SPINE_IDEAL,        EXEC_SPINE_TOL,        3)
wrist_plane_score  = gradual_score(avg_wrist_height_rel,EXEC_WRIST_HEIGHT_IDEAL, EXEC_WRIST_HEIGHT_TOL, 3)
hip_rot_score      = gradual_score(hip_rotation_delta,  EXEC_HIP_ROT_IDEAL,      EXEC_HIP_ROT_TOL,      2)

exec_score = round(elbow_exec_score + spine_exec_score + wrist_plane_score + hip_rot_score, 2)


# -------- FOOTWORK SCORE --------
ankle_b_positions = [d[4] for d in exec_data]
ankle_f_positions = [d[6] for d in exec_data]

initial_back_ankle  = ankle_b_positions[0]
final_back_ankle    = ankle_b_positions[-1]
initial_front_ankle = ankle_f_positions[0]
final_front_ankle   = ankle_f_positions[-1]

back_ankle_disp      = math.dist(initial_back_ankle, final_back_ankle)
front_ankle_fwd_disp = abs(final_front_ankle[0] - initial_front_ankle[0])

exec_back_knee  = min([d[2] for d in exec_data])
exec_front_knee = min([d[7] for d in exec_data])

IDEAL_BACK_ANKLE     = 0.03
IDEAL_FRONT_FWD_DISP = 0.03   # No forward stride — hook is backfoot
IDEAL_BACK_KNEE      = 120    # Deep back knee bend (more than pull)
IDEAL_FRONT_KNEE     = 125    # Aggressive pivot/swivel

BACK_ANKLE_TOL   = 0.05
FRONT_FWD_TOL    = 0.05
BACK_KNEE_TOL    = 25
FRONT_KNEE_TOL   = 25

back_anchor_score     = gradual_score(back_ankle_disp,     IDEAL_BACK_ANKLE,     BACK_ANKLE_TOL,   3)
front_no_stride_score = gradual_score(front_ankle_fwd_disp,IDEAL_FRONT_FWD_DISP, FRONT_FWD_TOL,    2)
back_knee_score       = gradual_score(exec_back_knee,      IDEAL_BACK_KNEE,      BACK_KNEE_TOL,    3)
front_knee_score      = gradual_score(exec_front_knee,     IDEAL_FRONT_KNEE,     FRONT_KNEE_TOL,   2)

foot_score = round(back_anchor_score + front_no_stride_score + back_knee_score + front_knee_score, 2)


# -------- FOLLOW THROUGH SCORE --------
elbow_angles = [d[1] for d in follow_data]
knee_angles  = [d[2] for d in follow_data]
spine_angles = [d[3] for d in follow_data]

# Hook has widest follow-through arc — bat wraps BEHIND the head from high plane
final_elbow = np.mean(elbow_angles[-5:])
ELBOW_FINISH_IDEAL = 70    # Arms more extended at finish than pull (wide arc)
ELBOW_FINISH_TOL   = 40

elbow_follow_score = gradual_score(final_elbow, ELBOW_FINISH_IDEAL, ELBOW_FINISH_TOL, 4)

# Spine — MUST stay tall; falling back = top edge off a hook is dangerous
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 7    # Tightest of all horizontal bat shots

spine_follow_score = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# Back knee must not straighten
knee_variance      = np.std(knee_angles)
KNEE_STABILITY_TOL = 12

knee_follow_score = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)


# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== HOOK SHOT — FINAL TRAINING REPORT =====")
print(f"Stance Score    : {stance_score}/10")
print(f"Execution Score : {exec_score}/10")
print(f"Footwork Score  : {foot_score}/10")
print(f"Follow Through  : {follow_score}/10")
print(f"\nTOTAL SCORE     : {total_score}/40")
