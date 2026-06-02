import cv2
import mediapipe as mp

from ball_detector import detect_ball
from pose_detector import detect_pose
from wide_detector import detect_wide
from height_no_ball_detector import detect_height_no_ball
from bouncer_detector import BouncerTracker
from match_manager import MatchManager
from utils import get_pixel

# ── Mediapipe landmark enum ──────────────────────────────────────────────────
mp_pose = mp.solutions.pose

# ── Initialise trackers ──────────────────────────────────────────────────────
bouncer_tracker = BouncerTracker()
match = MatchManager()

# ── State ────────────────────────────────────────────────────────────────────
decision       = "WAITING"
display_decision = "WAITING"        # persisted label (doesn't flicker every frame)
display_frames = 0                  # how many frames left to hold the label
DISPLAY_HOLD   = 45                 # ~1.5 s at 30 fps

# ── Camera ───────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam — check camera index.")

# ── Colour palette (BGR) ─────────────────────────────────────────────────────
COLOUR = {
    "LEGAL":               (0, 200, 0),
    "WIDE":                (0, 165, 255),
    "NO BALL (WAIST HIGH)":(0, 0, 255),
    "NO BALL (BOUNCER LIMIT)": (0, 0, 255),
    "OVER COMPLETE":       (255, 215, 0),
    "WAITING":             (180, 180, 180),
}

# ── Main loop ────────────────────────────────────────────────────────────────
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror so it feels like looking in a mirror (more intuitive for demos)
    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    # ── Ball detection ───────────────────────────────────────────────────────
    ball_x, ball_y = detect_ball(frame)   # also draws circle on frame

    # ── Pose detection ───────────────────────────────────────────────────────
    landmarks = detect_pose(frame)

    if landmarks:
        # Extract key landmarks
        ls_x, ls_y = get_pixel(landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER],  width, height)
        rs_x, rs_y = get_pixel(landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER], width, height)
        lh_x, lh_y = get_pixel(landmarks[mp_pose.PoseLandmark.LEFT_HIP],       width, height)
        rh_x, rh_y = get_pixel(landmarks[mp_pose.PoseLandmark.RIGHT_HIP],      width, height)

        # Derived reference lines
        waist_y    = int((lh_y + rh_y) / 2)
        shoulder_y = int((ls_y + rs_y) / 2)   # BUG FIX: average both shoulders

        # ── Reference line overlays ──────────────────────────────────────────
        cv2.line(frame, (0, waist_y),    (width, waist_y),    (255, 100,   0), 1)   # waist — blue
        cv2.line(frame, (0, shoulder_y), (width, shoulder_y), (0,   100, 255), 1)   # shoulder — orange

        # ── Detector calls ───────────────────────────────────────────────────
        wide = detect_wide(ball_x, ls_x, rs_x)

        # BUG FIX: pass actual bounce state from tracker (was always False)
        bouncer_no_ball = bouncer_tracker.update(ball_y, ls_y, rs_y)
        bounce_detected = bouncer_tracker.bounce_detected

        height_no_ball = detect_height_no_ball(ball_y, waist_y, bounce_detected)

        # ── Decision logic ───────────────────────────────────────────────────
        if ball_x is None:
            decision = "WAITING"
        elif wide:
            decision = "WIDE"
        elif height_no_ball:
            decision = "NO BALL (WAIST HIGH)"
        elif bouncer_no_ball:
            decision = "NO BALL (BOUNCER LIMIT)"
        else:
            decision = "LEGAL"

        # Notify match manager (transition-based counting)
        decision = match.update(decision)

        # Persist label for a brief hold period so it doesn't flicker
        if decision != "WAITING":
            display_decision = decision
            display_frames   = DISPLAY_HOLD
        else:
            if display_frames > 0:
                display_frames -= 1
            else:
                display_decision = "WAITING"

        # Reset bouncer & delivery tracker when a new legal/illegal ball finishes
        if decision in ("LEGAL", "WIDE", "NO BALL (WAIST HIGH)",
                        "NO BALL (BOUNCER LIMIT)", "OVER COMPLETE"):
            bouncer_tracker.reset_delivery()
            if decision == "OVER COMPLETE":
                bouncer_tracker.reset_over()

    # ── HUD overlay ─────────────────────────────────────────────────────────
    label_colour = COLOUR.get(display_decision, (180, 180, 180))

    # Decision banner — semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 70), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Decision text
    cv2.putText(frame, display_decision,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                label_colour, 3, cv2.LINE_AA)

    # Score display bar at bottom
    score_text = match.get_score_display()
    cv2.rectangle(frame, (0, height - 35), (width, height), (30, 30, 30), -1)
    cv2.putText(frame, score_text,
                (10, height - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (220, 220, 220), 1, cv2.LINE_AA)

    # Ball status indicator (top-right)
    ball_status = "BALL: DETECTED" if ball_x is not None else "BALL: NOT FOUND"
    ball_col    = (0, 200, 0) if ball_x is not None else (100, 100, 100)
    cv2.putText(frame, ball_status,
                (width - 230, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                ball_col, 2, cv2.LINE_AA)

    cv2.imshow("AI Cricket Umpire", frame)

    # BUG FIX: 'q' must be ord('q') — was comparing string to int, never worked
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()