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
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    middle_tip = hand_landmarks.landmark[12]
    middle_pip = hand_landmarks.landmark[10]
    ring_tip = hand_landmarks.landmark[16]
    ring_pip = hand_landmarks.landmark[14]
    pinky_tip = hand_landmarks.landmark[20]
    pinky_pip = hand_landmarks.landmark[18]

    thumb_up = thumb_tip.y < thumb_ip.y
    others_down = (index_tip.y > index_pip.y and
                   middle_tip.y > middle_pip.y and
                   ring_tip.y > ring_pip.y and
                   pinky_tip.y > pinky_pip.y)

    return thumb_up and others_down

# --------visibilty function----
def is_visibility_good(lm):
    important_ids = [0, 11, 13, 15, 23, 25, 27]  # nose, front shoulder, elbow, wrist, hip, knee, ankle
    vis = [lm[i].visibility for i in important_ids]
    return sum(vis)/len(vis) > 0.6
#--------------------------------


# gradual scoring function----------
def gradual_score(angle, ideal, tolerance, max_score):
    deviation = (angle - ideal) / tolerance
    score = max_score * (1 - deviation**2)
    return max(0, round(score, 2))

# -------- MediaPipe Setup --------
mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

pose = mp_pose.Pose()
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
    print("SHOW 👍 TO START")

# Use fast/adaptive timings for pre-recorded videos to prevent missing the action
delay_before_stance = 0.5 if VIDEO_PATH is not None else DELAY_BEFORE_STANCE
stance_duration     = 0.8 if VIDEO_PATH is not None else STANCE_DURATION

stance_start_time = None
follow_start_time = None

shot_detected = False
sustained_counter = 0
prev_wrist = None
prev_elbow_angle = None

# Data buffers
stance_data = []
exec_data = []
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
                        state = "DELAY_BEFORE_STANCE"
                        delay_start_time = current_time
                        print("GET READY - HOLD POSITION")
                        break

    # -------- POSE DETECTION --------
    pose_result = pose.process(rgb)

    if pose_result.pose_landmarks:
        mp_draw.draw_landmarks(frame, pose_result.pose_landmarks,
                               mp_pose.POSE_CONNECTIONS)

        lm = pose_result.pose_landmarks.landmark

        # visibility function
        if not is_visibility_good(lm):
            cv2.putText(frame, "Adjust Position - Low Visibility",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0,0,255), 2)
            cv2.imshow("Training Mode", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        # Using front-side landmarks (Left side for typical Right-Handed Batter)
        head = [lm[0].x, lm[0].y]          # Nose
        shoulder = [lm[11].x, lm[11].y]    # Left shoulder
        elbow = [lm[13].x, lm[13].y]       # Left elbow
        wrist = [lm[15].x, lm[15].y]       # Left wrist
        hip = [lm[23].x, lm[23].y]         # Left hip
        knee = [lm[25].x, lm[25].y]        # Left knee
        ankle = [lm[27].x, lm[27].y]       # Left ankle
        
        # Keep front_ankle alias for downstream compatibility
        front_ankle = ankle

        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        knee_angle = calculate_angle(hip, knee, ankle)
        spine_angle = calculate_angle(shoulder, hip, [hip[0], hip[1] - 0.1])


        # -------- DELAY BEFORE STANCE --------
        if state == "DELAY_BEFORE_STANCE":
            if current_time - delay_start_time >= delay_before_stance:
                state = "CHECK_STANCE"
                stance_start_time = current_time
                stance_data.clear()
                print("STARTING STANCE CAPTURE")
                
        # -------- STANCE PHASE --------
        if state == "CHECK_STANCE":
            stance_data.append((elbow_angle, knee_angle, spine_angle))

            if current_time - stance_start_time >= stance_duration:
                state = "RECORD_EXECUTION"
                print("STANCE LOCKED - PLAY SHOT")

        # -------- EXECUTION PHASE --------
        if state == "RECORD_EXECUTION":
            exec_data.append((wrist, elbow_angle, knee_angle, spine_angle, front_ankle, head, knee))

            if prev_wrist is not None and prev_elbow_angle is not None:
                # Wrist velocity
                wrist_vel = math.dist(prev_wrist, wrist)
                # Elbow angular velocity (change per frame)
                elbow_vel = abs(elbow_angle - prev_elbow_angle)
            else:
                wrist_vel = 0
                elbow_vel = 0

            # Combined trigger condition
            if wrist_vel > SHOT_VEL_THRESHOLD or elbow_vel > 8:
                sustained_counter += 1
            else:
                sustained_counter = 0

            if sustained_counter >= SUSTAINED_FRAMES:
                shot_detected = True
                follow_start_time = current_time
                state = "FOLLOW_THROUGH"
                print("SHOT DETECTED - HOLD FOLLOW THROUGH")

            prev_wrist = wrist
            prev_elbow_angle = elbow_angle

        # -------- FOLLOW THROUGH --------
        if state == "FOLLOW_THROUGH":
            follow_data.append((wrist,elbow_angle, knee_angle, spine_angle))

            if current_time - follow_start_time >= FOLLOW_THROUGH_TIME:
                break

    cv2.putText(frame, f"STATE: {state}", (20,40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Training Mode", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# ================= EVALUATION =================

if not shot_detected:
    print("\nSHOT NOT PLAYED")
    exit()

# -------- STANCE SCORE (GRADUAL) --------
stance_elbow = np.mean([d[0] for d in stance_data])
stance_knee = np.mean([d[1] for d in stance_data])
stance_spine = np.mean([d[2] for d in stance_data])

# Ideal biomechanical targets (Front Side)
KNEE_IDEAL = 165
SPINE_IDEAL = 10
ELBOW_IDEAL = 140

# Tolerances (how far deviation still acceptable)
KNEE_TOL = 20
SPINE_TOL = 15
ELBOW_TOL = 30

# Weighted scoring
knee_score  = gradual_score(stance_knee,  KNEE_IDEAL,  KNEE_TOL, 3)
spine_score = gradual_score(stance_spine, SPINE_IDEAL, SPINE_TOL, 3)
elbow_score = gradual_score(stance_elbow, ELBOW_IDEAL, ELBOW_TOL, 4)

stance_score = round(knee_score + spine_score + elbow_score, 2)

# -------- EXECUTION SCORE (GRADUAL) --------
exec_elbow = np.mean([d[1] for d in exec_data])
exec_spine = np.mean([d[3] for d in exec_data])

# Ideal targets (Front elbow should be high and bent slightly, leaning forward)
EXEC_ELBOW_IDEAL = 120
EXEC_SPINE_IDEAL = 25

# Tolerances
EXEC_ELBOW_TOL = 35
EXEC_SPINE_TOL = 20

elbow_exec_score = gradual_score(exec_elbow, EXEC_ELBOW_IDEAL, EXEC_ELBOW_TOL, 3)
spine_exec_score = gradual_score(exec_spine, EXEC_SPINE_IDEAL, EXEC_SPINE_TOL, 3)

# Head over knee (weight transfer forward)
exec_heads = [d[5] for d in exec_data]
exec_knees = [d[6] for d in exec_data]
head_knee_dist = np.mean([abs(h[0] - k[0]) for h, k in zip(exec_heads, exec_knees)])

IDEAL_HEAD_KNEE_DIST = 0.05
HEAD_KNEE_TOL = 0.1
head_score = gradual_score(head_knee_dist, IDEAL_HEAD_KNEE_DIST, HEAD_KNEE_TOL, 4)

exec_score = round(elbow_exec_score + spine_exec_score + head_score, 2)

# -------- FOOTWORK SCORE (IMPROVED) --------

# Extract front ankle positions
ankle_positions = [d[4] for d in exec_data]

initial_ankle = ankle_positions[0]
final_ankle = ankle_positions[-1]

# Forward displacement (X direction) - use abs for robustness if camera is flipped
forward_disp = abs(final_ankle[0] - initial_ankle[0])

# Lateral displacement (Y direction)
lateral_disp = abs(final_ankle[1] - initial_ankle[1])

# Knee angle minimum (We want to capture the deep lunge bend)
exec_knee = min([d[2] for d in exec_data]) 

# -------- Gradual Scoring --------

# Ideal values
IDEAL_FORWARD = 0.15 # Strong forward stride
IDEAL_KNEE = 110 # Front knee must bend deeply for a cover drive

# Tolerances
FORWARD_TOL = 0.10
KNEE_TOL = 30

# Score components
forward_score = gradual_score(forward_disp, IDEAL_FORWARD, FORWARD_TOL, 5)
knee_score = gradual_score(exec_knee, IDEAL_KNEE, KNEE_TOL, 5)
foot_score = round(forward_score + knee_score, 2)

# -------- FOLLOW THROUGH SCORE (IMPROVED) --------

# Extract data
wrist_positions = [d[0] for d in follow_data]
elbow_angles = [d[1] for d in follow_data]
knee_angles = [d[2] for d in follow_data]
spine_angles = [d[3] for d in follow_data]

# ---- 1️⃣ Elbow Finish Quality ----
final_elbow = np.mean(elbow_angles[-5:])  # last few frames
ELBOW_IDEAL = 80 # Front elbow bends & points up in follow-through
ELBOW_TOL = 40

elbow_follow_score = gradual_score(final_elbow, ELBOW_IDEAL, ELBOW_TOL, 4)

# ---- 2️⃣ Spine Stability ----
spine_variance = np.std(spine_angles)
SPINE_STABILITY_TOL = 10

spine_follow_score = gradual_score(spine_variance, 0, SPINE_STABILITY_TOL, 3)

# ---- 3️⃣ Knee Stability ----
knee_variance = np.std(knee_angles)
KNEE_STABILITY_TOL = 10

knee_follow_score = gradual_score(knee_variance, 0, KNEE_STABILITY_TOL, 3)

follow_score = round(elbow_follow_score + spine_follow_score + knee_follow_score, 2)


#----------TOTAL SCORING-------------# 
total_score = stance_score + exec_score + foot_score + follow_score


print("\n===== FINAL TRAINING REPORT =====")
print(f"Stance Score: {stance_score}/10")
print(f"Execution Score: {exec_score}/10")
print(f"Footwork Score: {foot_score}/10")
print(f"Follow Through Score: {follow_score}/10")
print(f"\nTOTAL SCORE: {total_score}/40")
