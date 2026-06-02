import cv2
import mediapipe as mp
import numpy as np
import math

# -------- Angle Calculation Function --------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.degrees(np.arccos(np.clip(cosine_angle, -1.0, 1.0)))

    return angle


# -------- MediaPipe Setup --------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# url = "http://10.102.66.58:8080/video"

cap = cv2.VideoCapture(0)

angle_file = open("joint_angles.txt", "w")
frame_id = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        # -------- Landmark Extraction (RIGHT HANDED BATSMAN) --------
        shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]

        elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                 landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]

        wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                  landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

        hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
               landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]

        knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]

        ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                  landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

        # -------- Angle Calculations --------
        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        knee_angle = calculate_angle(hip, knee, ankle)

        # Spine angle (shoulder-hip-vertical reference)
        vertical_point = [hip[0], hip[1] - 0.1]
        spine_angle = calculate_angle(shoulder, hip, vertical_point)

        # -------- Save Angles --------
        angle_file.write(
            f"Frame:{frame_id}, "
            f"Elbow:{elbow_angle:.2f}, "
            f"Knee:{knee_angle:.2f}, "
            f"Spine:{spine_angle:.2f}\n"
        )

        # -------- Display on Screen --------
        cv2.putText(frame, f"Elbow: {int(elbow_angle)}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, f"Knee: {int(knee_angle)}",
                    (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.putText(frame, f"Spine: {int(spine_angle)}",
                    (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    cv2.imshow("Training Mode - Angle Analysis", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

angle_file.close()
cap.release()
cv2.destroyAllWindows()
