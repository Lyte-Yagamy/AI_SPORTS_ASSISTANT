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
    # Pull shot is side-on — we need both sides visible well.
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
            cv2.imshow("Training Mode - PULL SHOT", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark Extraction — Pull Shot
        #
        # The Pull Shot is a BACKFOOT horizontal-bat shot played to a SHORT
        # delivery on or outside LEG-stump, hooking / pulling the ball through
        # the mid-wicket / square-leg region.
        #
        # Key differences from the Square Cut:
        #   • Ball is on OR outside LEG-stump (not off-stump)
        #   • Bat swing is more upward / looped (hitting a rising ball)
        #   • Front foot PIVOTS or swivels — weight transfers to BACK foot
        #     as the player moves INTO LINE with the short ball
        #   • Hips & shoulders ROTATE STRONGLY through the shot
        #   • Head must remain STILL and LEVEL — no ducking or pulling away
        #   • Back elbow comes HIGH to generate the upward arc of the swing
        #
        # Camera: side-on.  Both left & right sides tracked.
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

        # Back (right) side — crucial for back-foot weight and pivot
        shoulder_b = [lm[12].x, lm[12].y]
        elbow_b    = [lm[14].x, lm[14].y]
        wrist_b    = [lm[16].x, lm[16].y]
        hip_b      = [lm[24].x, lm[24].y]
        knee_b     = [lm[26].x, lm[26].y]
        ankle_b    = [lm[28].x, lm[28].y]

        # ---- Key Angles for Pull Shot ----

        # Leading (front) arm elbow — drives the high, looping horizontal swing
        elbow_angle = calculate_angle(shoulder_f, elbow_f, wrist_f)

        # Back knee angle — back foot absorbs, back knee should bend to load
        back_knee_angle  = calculate_angle(hip_b, knee_b, ankle_b)

        # Front knee angle — front leg SWIVELS/PIVOTS (knee lifts/rotates) —
        # a LOWER front knee angle here means the player is swivelling properly
        front_knee_angle = calculate_angle(hip_f, knee_f, ankle_f)

        # Spine angle — upright is critical; leaning back is a fault (top-edge risk)
        spine_angle = calculate_angle(shoulder_f, hip_f, [hip_f[0], hip_f[1] - 0.1])

        # Hip rotation proxy: horizontal distance between hips — as hips rotate
        # through the pull shot the distance between front/back hip changes
        hip_rotation_x = abs(hip_f[0] - hip_b[0])

        # Shoulder height difference — for pull shot the back (bottom) elbow must
        # come HIGH, so the back shoulder rises and the leading shoulder dips.
        # We measure the vertical difference between the two shoulders.
        shoulder_height_diff = abs(shoulder_f[1] - shoulder_b[1])   # larger = more tilt

        # For shot-trigger we use front wrist (top-hand speed)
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
                elbow_angle,          # 0 — arm position
                back_knee_angle,      # 1 — back knee flex
                spine_angle,          # 2 — spine uprightness
                front_knee_angle,     # 3 — front knee
                hip_rotation_x,       # 4 — hip width (side-on check)
                shoulder_height_diff  # 5 — shoulder level
            ))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE PULL SHOT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((
                wrist,                # 0 — bat speed trigger
                elbow_angle,          # 1 — leading elbow angle
                back_knee_angle,      # 2 — back knee (weight on back foot)
                spine_angle,          # 3 — spine stability
                ankle_b,              # 4 — back ankle (weight anchor)
                head,                 # 5 — head level
                ankle_f,              # 6 — front ankle (swivel reference)
                front_knee_angle,     # 7 — front knee swivel
                hip_rotation_x,       # 8 — hip rotation through ball
                shoulder_height_diff  # 9 — back elbow / shoulder tilt
            ))

            if prev_wrist is not None and prev_elbow_angle is not None:
                wrist_vel = math.dist(prev_wrist, wrist)
                elbow_vel = abs(elbow_angle - prev_elbow_angle)
            else:
                wrist_vel = 0
                elbow_vel = 0

            # Pull shot generates aggressive wrist turnover & elbow speed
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
    cv2.imshow("Training Mode - PULL SHOT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ================================================================
# PULL SHOT — BIOMECHANICAL TARGETS
#
# The Pull Shot is played to a short-pitched delivery on or outside
# the leg-stump that rises to around hip/chest height.
# The batter moves INSIDE the line and pulls the ball through
# mid-wicket / square-leg / fine-leg with a horizontal bat.
#
#   • Stance: Slightly wider than normal, weight CENTRED and balanced.
#     Knees lightly flexed — ready to transfer weight back quickly.
#     Spine upright.
#
#   • Execution:
#     - Back foot rocks ONTO ITS TOE as weight transfers to back leg.
#     - Front foot PIVOTS / SWIVELS — the front knee bends and turns
#       inward, allowing hips to fully rotate THROUGH the ball.
#     - Hips ROTATE STRONGLY — this is the power source of the pull.
#     - Back elbow comes HIGH (above shoulder level) to generate the
#       upward-looping horizontal arc of the bat.
#     - Head STAYS LEVEL with the ball — does NOT pull away or duck.
#       Eyes must track the ball all the way.
#     - Bat meets ball in front of the face — not too early or late.
#
#   • Follow-through:
#     - Bat wraps all the way around, finishing over / behind the
#       shoulder on the leg side.
#     - Arms FULLY EXTEND before wrapping over.
#     - Hips finish fully open (facing the bowler).
#     - Back knee stays bent — do NOT straighten up.
#     - Spine must stay UPRIGHT — falling backward leads to top-edges.
# ================================================================


# -------- STANCE SCORE --------
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])
stance_spine      = np.mean([d[2] for d in stance_data])
stance_front_knee = np.mean([d[3] for d in stance_data])
stance_hip_w      = np.mean([d[4] for d in stance_data])  # hip width (balanced base)

# ---- Pull Shot Stance Targets ----
STANCE_ELBOW_IDEAL     = 145   # Relaxed guard — arms loose, not stiff
STANCE_BACK_KNEE_IDEAL = 155   # Slightly flexed, weight centred
STANCE_SPINE_IDEAL     = 10    # Upright spine, not hunched
STANCE_FRONT_KNEE_IDEAL = 158  # Front knee flexed — primed to swivel
STANCE_HIP_W_IDEAL     = 0.18  # Decent stable base width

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

# ---- Hip Rotation ----
# During the Pull Shot the hips rotate FULLY through — we measure how much
# the hip_rotation_x CHANGES from start to end of execution (it should decrease
# as the batter's hips open up and face the camera more square-on).
hip_xs = [d[8] for d in exec_data]
hip_rotation_delta = hip_xs[0] - hip_xs[-1]   # positive = hips opened up (good)

# ---- Shoulder Tilt ----
# Back-elbow-high means the back shoulder rises — shoulder_height_diff should be
# meaningful (back shoulder noticeably higher than front shoulder during the swing).
exec_shoulder_diffs = [d[9] for d in exec_data]
exec_shoulder_tilt  = np.mean(exec_shoulder_diffs)

# ---- Head remains level ----
# Head (nose) Y-coordinate should not drop significantly during execution —
# if the head ducks, the batter is not watching the ball and may top-edge.
head_ys = [d[5][1] for d in exec_data]
head_y_variance = np.std(head_ys)   # LOW variance = head stays level (good)

# ---- Biomechanical Targets ----
EXEC_ELBOW_IDEAL          = 95    # Leading elbow comes through and extends
EXEC_SPINE_IDEAL          = 12    # Spine upright — must NOT lean back or fall off
EXEC_HIP_ROTATION_IDEAL   = 0.05  # Positive delta = hips rotating toward bowler
EXEC_SHOULDER_TILT_IDEAL  = 0.06  # Back shoulder higher than front during swing
EXEC_HEAD_STEADY_IDEAL    = 0     # Zero variance is ideal
EXEC_HEAD_STEADY_TOL      = 0.025 # Any more = head is moving too much

EXEC_ELBOW_TOL         = 35
EXEC_SPINE_TOL         = 15
EXEC_HIP_ROTATION_TOL  = 0.07
EXEC_SHOULDER_TILT_TOL = 0.05

elbow_exec_score        = gradual_score(exec_elbow,          EXEC_ELBOW_IDEAL,         EXEC_ELBOW_TOL,         3)
spine_exec_score        = gradual_score(exec_spine,          EXEC_SPINE_IDEAL,         EXEC_SPINE_TOL,         3)
hip_rotation_score      = gradual_score(hip_rotation_delta,  EXEC_HIP_ROTATION_IDEAL,  EXEC_HIP_ROTATION_TOL,  2)
head_steady_score       = gradual_score(head_y_variance,     EXEC_HEAD_STEADY_IDEAL,   EXEC_HEAD_STEADY_TOL,   2)

exec_score = round(elbow_exec_score + spine_exec_score + hip_rotation_score + head_steady_score, 2)


# -------- FOOTWORK SCORE --------
# Pull Shot footwork:
#   1. Back ankle stays PLANTED / rocks gently onto toes — minimal displacement.
#   2. Back knee bends deeply to load and receive the weight transfer.
#   3. Front foot PIVOTS / SWIVELS inward — front ankle will show lateral
#      displacement (turning) but NOT forward displacement (no stride).
#   4. Front knee bends more than in a Square Cut (swivel = deeper bend).

ankle_b_positions = [d[4] for d in exec_data]
ankle_f_positions = [d[6] for d in exec_data]

initial_back_ankle  = ankle_b_positions[0]
final_back_ankle    = ankle_b_positions[-1]
initial_front_ankle = ankle_f_positions[0]
final_front_ankle   = ankle_f_positions[-1]

# Back ankle total displacement — should be small (stays grounded)
back_ankle_disp = math.dist(initial_back_ankle, final_back_ankle)

# Front ankle: we want LATERAL movement (swivel) but NOT forward stride.
front_ankle_fwd_disp = abs(final_front_ankle[0] - initial_front_ankle[0])  # should be small (no stride)
front_ankle_lat_disp = abs(final_front_ankle[1] - initial_front_ankle[1])  # some lateral is fine (pivot)

exec_back_knee  = min([d[2] for d in exec_data])   # back knee bends to absorb
exec_front_knee = min([d[7] for d in exec_data])   # front knee bends during swivel

# ---- Targets ----
IDEAL_BACK_ANKLE     = 0.03   # Back foot barely moves — planted pivot
IDEAL_FRONT_FWD_DISP = 0.03   # Front foot should NOT stride forward
IDEAL_BACK_KNEE      = 125    # Back knee bends considerably to receive weight
IDEAL_FRONT_KNEE     = 130    # Front knee bends more than Square Cut (swivel)

BACK_ANKLE_TOL     = 0.05
FRONT_FWD_TOL      = 0.05
BACK_KNEE_TOL      = 25
FRONT_KNEE_TOL     = 25

back_anchor_score   = gradual_score(back_ankle_disp,     IDEAL_BACK_ANKLE,     BACK_ANKLE_TOL,   3)
front_no_stride_score = gradual_score(front_ankle_fwd_disp, IDEAL_FRONT_FWD_DISP, FRONT_FWD_TOL, 2)
back_knee_score     = gradual_score(exec_back_knee,       IDEAL_BACK_KNEE,      BACK_KNEE_TOL,   3)
front_knee_score    = gradual_score(exec_front_knee,      IDEAL_FRONT_KNEE,     FRONT_KNEE_TOL,  2)

foot_score = round(back_anchor_score + front_no_stride_score + back_knee_score + front_knee_score, 2)


# -------- FOLLOW THROUGH SCORE --------
wrist_positions = [d[0] for d in follow_data]
elbow_angles    = [d[1] for d in follow_data]
knee_angles     = [d[2] for d in follow_data]   # back knee angles
spine_angles    = [d[3] for d in follow_data]

# 1️⃣ Elbow Finish — Pull Shot follow-through is a BIG wrap:
#    Arms extend fully then bat wraps all the way over the front shoulder.
#    The final elbow angle will be QUITE OPEN as arms fully extend THEN wrap.
final_elbow = np.mean(elbow_angles[-5:])
ELBOW_FINISH_IDEAL = 80    # Arms extend wide before wrapping over shoulder
ELBOW_FINISH_TOL   = 40

elbow_follow_score = gradual_score(final_elbow, ELBOW_FINISH_IDEAL, ELBOW_FINISH_TOL, 4)

# 2️⃣ Spine Stability — the most critical error in the Pull Shot:
#    Falling BACKWARD or leaning away causes top-edges over fine-leg.
#    Spine must stay upright through the entire follow-through.
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 8    # Very tight — falling back is the #1 pull-shot fault

spine_follow_score = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# 3️⃣ Back Knee Consistency — knee must stay bent throughout follow-through.
#    Straightening the back leg = balance loss + loss of power.
knee_variance      = np.std(knee_angles)
KNEE_STABILITY_TOL = 12

knee_follow_score = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)


# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== PULL SHOT — FINAL TRAINING REPORT =====")
print(f"Stance Score    : {stance_score}/10")
print(f"Execution Score : {exec_score}/10")
print(f"Footwork Score  : {foot_score}/10")
print(f"Follow Through  : {follow_score}/10")
print(f"\nTOTAL SCORE     : {total_score}/40")
