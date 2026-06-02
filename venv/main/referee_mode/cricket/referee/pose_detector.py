import mediapipe as mp
import cv2

mp_pose = mp.solutions.pose

# Explicit confidence thresholds for stable, accurate landmark tracking.
# model_complexity=1 gives a good balance between speed and accuracy.
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

def detect_pose(frame):
    """
    Detects pose landmarks in a BGR frame.

    Returns:
        List of landmarks if detected, else None.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False          # performance optimisation
    results = pose.process(rgb)
    rgb.flags.writeable = True

    if results.pose_landmarks:
        return results.pose_landmarks.landmark

    return None