import cv2
import mediapipe as mp
import numpy as np
import math
import time

# ================= CONFIG =================
SHOT_VEL_THRESHOLD = 0.015
SUSTAINED_FRAMES   = 5
SHOT_WINDOW        = 3
STANCE_DURATION    = 2.5
FOLLOW_THROUGH_TIME = 1.5
DELAY_BEFORE_STANCE = 4   # seconds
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
    # For a side-on Square Cut, both sides are visible from the front/side camera.
    # Check nose, both shoulders, elbows, wrists, hips, knees, ankles.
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
    print("SHOW 👍 TO START — SQUARE CUT MODE")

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
            cv2.imshow("Training Mode - SQUARE CUT", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # ------------------------------------------------------------------
        # Landmark Extraction — Square Cut
        #
        # The Square Cut is a BACKFOOT horizontal-bat shot played square on the
        # off side to a short-pitched delivery on / outside off-stump.
        #
        # Camera angle: side-on OR slight front angle works best.
        # We track BOTH sides:
        #   Front (left)  side → landmarks 11,13,15,23,25,27  (closest to camera)
        #   Back  (right) side → landmarks 12,14,16,24,26,28  (further from camera)
        #
        # Key movements:
        #   • Back foot stays planted as pivot; player reaches back / across
        #   • Front foot may lift slightly or stay lightly grounded (not a big stride)
        #   • Horizontal bat swing — elbow comes through high
        #   • Head stays level and watches ball closely (important!)
        #   • Weight sits predominantly on the BACK foot throughout
        # ------------------------------------------------------------------

        head = [lm[0].x,  lm[0].y]   # Nose

        # Front (left) side — top hand / leading arm
        shoulder_f = [lm[11].x, lm[11].y]
        elbow_f    = [lm[13].x, lm[13].y]
        wrist_f    = [lm[15].x, lm[15].y]
        hip_f      = [lm[23].x, lm[23].y]
        knee_f     = [lm[25].x, lm[25].y]
        ankle_f    = [lm[27].x, lm[27].y]

        # Back (right) side — crucial for Square Cut footwork
        shoulder_b = [lm[12].x, lm[12].y]
        elbow_b    = [lm[14].x, lm[14].y]
        wrist_b    = [lm[16].x, lm[16].y]
        hip_b      = [lm[24].x, lm[24].y]
        knee_b     = [lm[26].x, lm[26].y]
        ankle_b    = [lm[28].x, lm[28].y]

        # ---- Key angles for Square Cut ----

        # Elbow angle on the FRONT (leading) arm — drives the horizontal swing
        elbow_angle = calculate_angle(shoulder_f, elbow_f, wrist_f)

        # Back knee angle — Square Cut is a backfoot shot; back knee must bend
        back_knee_angle  = calculate_angle(hip_b, knee_b, ankle_b)

        # Front knee angle — front leg mostly straight or slightly bent (not lunging)
        front_knee_angle = calculate_angle(hip_f, knee_f, ankle_f)

        # Spine angle (vertical reference from left shoulder → hip → downward)
        spine_angle = calculate_angle(shoulder_f, hip_f, [hip_f[0], hip_f[1] - 0.1])

        # Shoulder rotation angle: angle between the two shoulder points
        # gives us how "open" the shoulders are relative to the line of the ball.
        # For a Square Cut the shoulders rotate through significantly (open up).
        shoulder_width_x = abs(shoulder_f[0] - shoulder_b[0])   # horizontal spread

        # For the wrist speed trigger we use the FRONT wrist (top hand)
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
                elbow_angle,       # 0
                back_knee_angle,   # 1
                spine_angle,       # 2
                front_knee_angle,  # 3
                shoulder_width_x   # 4  — shoulder alignment / side-on check
            ))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY THE SQUARE CUT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((
                wrist,             # 0  — bat-speed trigger
                elbow_angle,       # 1
                back_knee_angle,   # 2
                spine_angle,       # 3
                ankle_b,           # 4  — back ankle (footwork anchor)
                head,              # 5  — head position (must stay over ball)
                knee_f,            # 6  — front knee position
                front_knee_angle,  # 7
                ankle_f,           # 8  — front ankle (should stay grounded)
                shoulder_width_x   # 9  — shoulder opening during swing
            ))

            if prev_wrist is not None and prev_elbow_angle is not None:
                wrist_vel = math.dist(prev_wrist, wrist)
                elbow_vel = abs(elbow_angle - prev_elbow_angle)
            else:
                wrist_vel = 0
                elbow_vel = 0

            # Square Cut — wrist speed is the primary trigger;
            # elbow can move quickly as shoulder rotates.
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
    cv2.imshow("Training Mode - SQUARE CUT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# ================================================================
# SQUARE CUT — BIOMECHANICAL TARGETS
#
# The Square Cut is played to a short-pitched delivery on or outside
# off-stump.  The ball is hit square or behind square on the off-side.
# Key characteristics:
#
#   • Stance: Wide base, back foot parallel to the batting crease or
#     slightly pointing toward point.  Both knees slightly flexed.
#     Weight is CENTRED — ready to transfer back quickly.
#     Shoulders stay relatively side-on (closed) initially.
#
#   • Execution: BACK FOOT stays PLANTED and acts as the pivot.
#     Front foot stays DOWN (may shuffle slightly across — NOT a big
#     stride forward).  Shoulders ROTATE OPEN through the shot.
#     Leading elbow comes through HIGH — this drives the horizontal
#     bat swing.  Bat travels in a FLAT, horizontal arc.
#     Head must STAY DOWN and watch the ball — crucial for top edge avoidance.
#
#   • Follow-through: Bat wraps AROUND THE BODY horizontally — arms
#     fully extend then wrap through.  Back knee stays flexed throughout.
#     Spine stays upright — no falling away to leg-side (falling away
#     is the most common error — leads to top-edges and mistimed cuts).
# ================================================================


# -------- STANCE SCORE --------
stance_elbow      = np.mean([d[0] for d in stance_data])
stance_back_knee  = np.mean([d[1] for d in stance_data])
stance_spine      = np.mean([d[2] for d in stance_data])
stance_front_knee = np.mean([d[3] for d in stance_data])
stance_shoulder_w = np.mean([d[4] for d in stance_data])   # shoulder spread

# ---- Square Cut Stance Targets ----
# Relaxed arms, slightly wide base, weight centred, knees flexed
STANCE_ELBOW_IDEAL      = 145   # Relaxed, arms hanging — not stiff
STANCE_BACK_KNEE_IDEAL  = 155   # Slightly flexed — ready to push off
STANCE_SPINE_IDEAL      = 10    # Upright spine — not hunched
STANCE_FRONT_KNEE_IDEAL = 160   # Front knee slightly flexed too
STANCE_SHOULDER_W_IDEAL = 0.20  # Reasonable side-on width between shoulders

STANCE_ELBOW_TOL      = 25
STANCE_BACK_KNEE_TOL  = 20
STANCE_SPINE_TOL      = 12
STANCE_FRONT_KNEE_TOL = 15
STANCE_SHOULDER_W_TOL = 0.10

elbow_stance_score      = gradual_score(stance_elbow,      STANCE_ELBOW_IDEAL,      STANCE_ELBOW_TOL,      2)
back_knee_stance_score  = gradual_score(stance_back_knee,  STANCE_BACK_KNEE_IDEAL,  STANCE_BACK_KNEE_TOL,  3)
spine_stance_score      = gradual_score(stance_spine,      STANCE_SPINE_IDEAL,      STANCE_SPINE_TOL,      2)
front_knee_stance_score = gradual_score(stance_front_knee, STANCE_FRONT_KNEE_IDEAL, STANCE_FRONT_KNEE_TOL, 2)
shoulder_stance_score   = gradual_score(stance_shoulder_w, STANCE_SHOULDER_W_IDEAL, STANCE_SHOULDER_W_TOL, 1)

stance_score = round(
    elbow_stance_score + back_knee_stance_score + spine_stance_score +
    front_knee_stance_score + shoulder_stance_score, 2
)


# -------- EXECUTION SCORE --------
exec_elbow       = np.mean([d[1] for d in exec_data])
exec_spine       = np.mean([d[3] for d in exec_data])
exec_shoulder_ws = [d[9] for d in exec_data]

# ---- Shoulder Rotation ----
# During a Square Cut the shoulders rotate OPEN (open up to the off-side).
# The shoulder width_x (horizontal spread as seen by camera) INCREASES as
# the player turns through the ball.  We measure the CHANGE in shoulder width.
shoulder_open_delta = exec_shoulder_ws[-1] - exec_shoulder_ws[0]   # should increase

# ---- Head over ball ----
# During execution head should stay BEHIND the ball — horizontally close to
# the back foot to avoid falling away to leg side.
exec_heads     = [d[5]  for d in exec_data]
exec_back_feet = [d[4]  for d in exec_data]   # back ankle as positional ref
head_ankle_dist = np.mean([abs(h[0] - a[0]) for h, a in zip(exec_heads, exec_back_feet)])

# ---- Biomechanical Targets ----
EXEC_ELBOW_IDEAL        = 100   # Elbow comes through and extends — horizontal swing
EXEC_SPINE_IDEAL        = 12    # Spine upright — must NOT fall away to leg side
EXEC_SHOULDER_OPEN_IDEAL = 0.05  # Positive rotation (shoulder opening) is good
EXEC_HEAD_ANKLE_IDEAL   = 0.08  # Head not too far from back foot (stays back)

EXEC_ELBOW_TOL          = 35
EXEC_SPINE_TOL          = 15
EXEC_SHOULDER_OPEN_TOL  = 0.08
EXEC_HEAD_ANKLE_TOL     = 0.12

elbow_exec_score        = gradual_score(exec_elbow,          EXEC_ELBOW_IDEAL,        EXEC_ELBOW_TOL,        3)
spine_exec_score        = gradual_score(exec_spine,          EXEC_SPINE_IDEAL,        EXEC_SPINE_TOL,        3)
shoulder_open_score     = gradual_score(shoulder_open_delta, EXEC_SHOULDER_OPEN_IDEAL, EXEC_SHOULDER_OPEN_TOL, 2)
head_back_score         = gradual_score(head_ankle_dist,     EXEC_HEAD_ANKLE_IDEAL,   EXEC_HEAD_ANKLE_TOL,   2)

exec_score = round(elbow_exec_score + spine_exec_score + shoulder_open_score + head_back_score, 2)


# -------- FOOTWORK SCORE --------
# Square Cut footwork:
#   1. Back ankle stays PLANTED — it is the pivot.  Minimal displacement.
#   2. Back knee bends to load and absorbs force during the shot.
#   3. Front foot stays DOWN (may shuffle slightly across but does NOT stride forward).
#      Front ankle displacement should remain very small.

ankle_b_positions = [d[4] for d in exec_data]   # back ankle
ankle_f_positions = [d[8] for d in exec_data]   # front ankle

initial_back_ankle  = ankle_b_positions[0]
final_back_ankle    = ankle_b_positions[-1]
initial_front_ankle = ankle_f_positions[0]
final_front_ankle   = ankle_f_positions[-1]

back_ankle_disp  = math.dist(initial_back_ankle, final_back_ankle)   # small = GOOD
front_ankle_disp = math.dist(initial_front_ankle, final_front_ankle) # small = GOOD

exec_back_knee   = min([d[2] for d in exec_data])   # back knee should bend to load
exec_front_knee  = np.mean([d[7] for d in exec_data])  # front knee mostly straight

# ---- Targets ----
IDEAL_BACK_ANKLE  = 0.03   # Back foot barely moves — it's the pivot
IDEAL_FRONT_ANKLE = 0.04   # Front foot stays almost still too
IDEAL_BACK_KNEE   = 130    # Back knee bends as player loads into the cut
IDEAL_FRONT_KNEE  = 162    # Front knee largely straight — no forward lunge

BACK_ANKLE_TOL  = 0.05
FRONT_ANKLE_TOL = 0.06
BACK_KNEE_TOL   = 25
FRONT_KNEE_TOL  = 18

back_anchor_score  = gradual_score(back_ankle_disp,  IDEAL_BACK_ANKLE,  BACK_ANKLE_TOL,  3)
front_anchor_score = gradual_score(front_ankle_disp, IDEAL_FRONT_ANKLE, FRONT_ANKLE_TOL, 2)
back_knee_score    = gradual_score(exec_back_knee,   IDEAL_BACK_KNEE,   BACK_KNEE_TOL,   3)
front_knee_score   = gradual_score(exec_front_knee,  IDEAL_FRONT_KNEE,  FRONT_KNEE_TOL,  2)

foot_score = round(back_anchor_score + front_anchor_score + back_knee_score + front_knee_score, 2)


# -------- FOLLOW THROUGH SCORE --------
wrist_positions = [d[0] for d in follow_data]
elbow_angles    = [d[1] for d in follow_data]
knee_angles     = [d[2] for d in follow_data]   # back knee angles
spine_angles    = [d[3] for d in follow_data]

# 1️⃣ Elbow Finish — Square Cut follow-through:
#    Arms extend and wrap around horizontally — elbow finishes much more extended
#    than in the drives.  Bat travels flat and wraps AROUND the body.
final_elbow = np.mean(elbow_angles[-5:])
ELBOW_FINISH_IDEAL = 90    # Arms extend through then wrap — medium-open elbow angle
ELBOW_FINISH_TOL   = 40

elbow_follow_score = gradual_score(final_elbow, ELBOW_FINISH_IDEAL, ELBOW_FINISH_TOL, 4)

# 2️⃣ Spine Stability — the most common error in the Square Cut:
#    falling away to the leg-side with spine.  Spine must stay UPRIGHT and stable.
#    We penalise HIGH variance (wobbling / collapsing spine angle).
spine_variance      = np.std(spine_angles)
SPINE_STABILITY_TOL = 8    # Tight tolerance — spine collapsing is a serious fault

spine_follow_score  = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# 3️⃣ Back Knee Consistency — knee must stay BENT throughout the follow-through.
#    Straightening up early causes loss of balance and often a top-edge.
knee_variance      = np.std(knee_angles)
KNEE_STABILITY_TOL = 12

knee_follow_score  = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)


# -------- TOTAL SCORE --------
total_score = stance_score + exec_score + foot_score + follow_score

print("\n===== SQUARE CUT — FINAL TRAINING REPORT =====")
print(f"Stance Score    : {stance_score}/10")
print(f"Execution Score : {exec_score}/10")
print(f"Footwork Score  : {foot_score}/10")
print(f"Follow Through  : {follow_score}/10")
print(f"\nTOTAL SCORE     : {total_score}/40")

# -------- Detailed Feedback --------
print("\n===== DETAILED FEEDBACK =====")

if stance_back_knee < STANCE_BACK_KNEE_IDEAL - STANCE_BACK_KNEE_TOL:
    print("⚠  Stance: Back knee is too stiff — flex it slightly to prepare for the cut.")
elif stance_back_knee > STANCE_BACK_KNEE_IDEAL + STANCE_BACK_KNEE_TOL:
    print("⚠  Stance: Back knee is over-bent — set a more balanced base.")

if stance_spine > STANCE_SPINE_IDEAL + STANCE_SPINE_TOL:
    print("⚠  Stance: You are bending forward too much — stand taller at the crease.")

if exec_spine > EXEC_SPINE_IDEAL + EXEC_SPINE_TOL:
    print("⚠  Execution: Spine is falling away to leg side — keep your head over the ball.")

if shoulder_open_delta < 0:
    print("⚠  Execution: Shoulders are not rotating through the shot — drive the leading elbow.")

if head_ankle_dist > EXEC_HEAD_ANKLE_IDEAL + EXEC_HEAD_ANKLE_TOL:
    print("⚠  Execution: Head is drifting too far from the back foot — stay over the ball.")

if back_ankle_disp > IDEAL_BACK_ANKLE + BACK_ANKLE_TOL:
    print("⚠  Footwork: Back foot is moving too much — plant it firmly as your pivot.")

if front_ankle_disp > IDEAL_FRONT_ANKLE + FRONT_ANKLE_TOL:
    print("⚠  Footwork: Front foot is striding forward — the Square Cut does not need a stride.")

if exec_back_knee > IDEAL_BACK_KNEE + BACK_KNEE_TOL:
    print("⚠  Footwork: Back knee is not bending enough into the shot — load onto it.")

if spine_variance > SPINE_STABILITY_TOL:
    print("⚠  Follow-through: Spine is unstable — avoid falling away during the follow-through.")

if knee_variance > KNEE_STABILITY_TOL:
    print("⚠  Follow-through: Back knee is straightening — keep it bent all the way through.")

if final_elbow > ELBOW_FINISH_IDEAL + ELBOW_FINISH_TOL:
    print("⚠  Follow-through: Arms are not extending fully — let the bat wrap around naturally.")

if total_score >= 35:
    print("\n✅ Excellent Square Cut! Outstanding technique.")
elif total_score >= 28:
    print("\n✅ Good Square Cut! Minor refinements needed.")
elif total_score >= 20:
    print("\n⚡ Decent attempt — work on the areas highlighted above.")
else:
    print("\n❌ Needs improvement — focus on back foot pivot and head position.")
