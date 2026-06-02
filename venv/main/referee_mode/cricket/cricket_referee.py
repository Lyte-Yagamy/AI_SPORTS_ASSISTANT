"""
============================================================
  CRICKET REFEREE SYSTEM  —  Prototype (Single Webcam)
============================================================
Detections:
  1. Wide Ball       — off-side boundary | leg-side unplayed
  2. No Ball (Height)— full toss above batsman waist
  3. No Ball (Bouncer)— more than 2 bouncers in an over
Over Tracker — 6 legal deliveries = 1 over
Handedness  — left-handed batsman auto-detected; off/leg
              sides shift automatically.
Controls:
  👍  Thumbs-up  → start a delivery
  Q             → quit
============================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
from collections import deque

# ═══════════════════════════════════════════════════════════
#  CONFIGURATION
# ═══════════════════════════════════════════════════════════
CAMERA_INDEX          = 0

# Ball detection
BALL_MIN_RADIUS       = 5      # px — ignore tiny blobs
BALL_MAX_RADIUS       = 60     # px — ignore huge blobs
BALL_TRAIL_LEN        = 30     # frames to keep trajectory
MOG2_HISTORY          = 300
MOG2_THRESHOLD        = 25

# Wide boundaries (multiplier of half-shoulder-width from batsman centre)
WIDE_OFF_FACTOR       = 2.4    # off-side: ball must be beyond this
WIDE_LEG_FACTOR       = 1.8    # leg-side: ball on this side without contact

# Delivery lifecycle
DELIVERY_ACTIVE_SEC   = 4.0    # seconds a delivery stays "active"
RESULT_DISPLAY_SEC    = 3.0    # seconds to show decision banner

# Bouncer detection
BOUNCER_PEAK_RATIO    = 0.90   # ball peak y < head_y * 0.90 → bouncer
MAX_BOUNCERS_PER_OVER = 2

# Height no-ball
WAIST_RATIO           = 0.75   # fraction from top of head to feet = waist

# Ball colour (red cricket ball, two HSV ranges)
BALL_HSV_LOWER1       = np.array([0,   120,  70])
BALL_HSV_UPPER1       = np.array([10,  255, 255])
BALL_HSV_LOWER2       = np.array([170, 120,  70])
BALL_HSV_UPPER2       = np.array([180, 255, 255])

# ═══════════════════════════════════════════════════════════
#  COLOURS  (BGR)
# ═══════════════════════════════════════════════════════════
C_WHITE   = (255, 255, 255)
C_BLACK   = (0,   0,   0)
C_GREEN   = (0,   220,  0)
C_RED     = (0,   0,   220)
C_YELLOW  = (0,   220, 220)
C_BLUE    = (220, 120,   0)
C_ORANGE  = (0,   140, 255)
C_CYAN    = (255, 200,   0)
C_PURPLE  = (200,   0, 180)
C_LIME    = (0,   255, 128)

# ═══════════════════════════════════════════════════════════
#  MEDIAPIPE SETUP
# ═══════════════════════════════════════════════════════════
mp_pose  = mp.solutions.pose
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

pose_sol  = mp_pose.Pose(min_detection_confidence=0.5,
                         min_tracking_confidence=0.5)
hands_sol = mp_hands.Hands(max_num_hands=2,
                           min_detection_confidence=0.6,
                           min_tracking_confidence=0.5)

# ═══════════════════════════════════════════════════════════
#  BACKGROUND SUBTRACTOR
# ═══════════════════════════════════════════════════════════
bg_sub = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY,
            varThreshold=MOG2_THRESHOLD,
            detectShadows=False)

# ═══════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════

def put_text_bg(img, text, pos, font_scale=0.75, fg=C_WHITE, bg=C_BLACK,
                thickness=2, padding=6):
    """Draw text with a filled background rectangle."""
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), bl = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = pos
    cv2.rectangle(img,
                  (x - padding, y - th - padding),
                  (x + tw + padding, y + bl + padding),
                  bg, -1)
    cv2.putText(img, text, (x, y), font, font_scale, fg, thickness,
                cv2.LINE_AA)


def draw_dashed_line(img, pt1, pt2, color, thickness=2, dash_len=12, gap_len=8):
    """Draw a dashed line between two points."""
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    dist = math.hypot(dx, dy)
    if dist == 0:
        return
    steps = int(dist / (dash_len + gap_len))
    for i in range(steps + 1):
        s = i * (dash_len + gap_len) / dist
        e = min(s + dash_len / dist, 1.0)
        xs = int(pt1[0] + s * dx)
        ys = int(pt1[1] + s * dy)
        xe = int(pt1[0] + e * dx)
        ye = int(pt1[1] + e * dy)
        cv2.line(img, (xs, ys), (xe, ye), color, thickness, cv2.LINE_AA)


def is_thumbs_up(hand_landmarks):
    """Return True if the hand shows a thumbs-up gesture."""
    lm = hand_landmarks.landmark
    thumb_up   = lm[4].y  < lm[3].y  < lm[2].y
    index_down = lm[8].y  > lm[6].y
    mid_down   = lm[12].y > lm[10].y
    ring_down  = lm[16].y > lm[14].y
    pinky_down = lm[20].y > lm[18].y
    return thumb_up and index_down and mid_down and ring_down and pinky_down


def px(lm_pt, W, H):
    """Convert normalised MediaPipe landmark to pixel coords."""
    return int(lm_pt.x * W), int(lm_pt.y * H)


# ═══════════════════════════════════════════════════════════
#  BALL DETECTOR
# ═══════════════════════════════════════════════════════════

class BallDetector:
    """Detect a cricket ball in a frame using motion + colour masks."""

    def __init__(self):
        self.trail = deque(maxlen=BALL_TRAIL_LEN)   # list of (x,y) or None
        self.smoothed = None                         # last known smooth centre

    def detect(self, frame, fg_mask):
        """
        Returns (cx, cy) ball centre in pixels, or None.
        Combines MOG2 foreground mask with HSV red-colour mask.
        """
        H, W = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Red-colour mask (two hue ranges for red)
        mask1 = cv2.inRange(hsv, BALL_HSV_LOWER1, BALL_HSV_UPPER1)
        mask2 = cv2.inRange(hsv, BALL_HSV_LOWER2, BALL_HSV_UPPER2)
        color_mask = cv2.bitwise_or(mask1, mask2)

        # Combine motion + colour
        combined = cv2.bitwise_and(fg_mask, color_mask)

        # Also try motion alone for non-red balls (white training balls)
        # dilate motion mask and try
        motion_only = cv2.dilate(fg_mask, None, iterations=2)

        # Prefer color+motion; fall back to motion-only
        for mask in [combined, motion_only]:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                    np.ones((3, 3), np.uint8))
            mask = cv2.dilate(mask, None, iterations=2)
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            best = None
            best_score = -1
            for c in cnts:
                area = cv2.contourArea(c)
                if area < 60:
                    continue
                (cx, cy), r = cv2.minEnclosingCircle(c)
                if not (BALL_MIN_RADIUS <= r <= BALL_MAX_RADIUS):
                    continue
                # Higher score for rounder, smaller blobs
                hull  = cv2.convexHull(c)
                circularity = area / (math.pi * r * r + 1e-9)
                score = circularity * (1 / (r + 1))
                if score > best_score:
                    best_score = score
                    best = (int(cx), int(cy))
            if best:
                self.trail.append(best)
                self.smoothed = best
                return best

        self.trail.append(None)
        return None

    def draw_trail(self, frame):
        pts = [p for p in self.trail if p is not None]
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            thick = max(1, int(alpha * 5))
            color = (int(0 + alpha * 255),
                     int(200 - alpha * 200),
                     int(200))
            cv2.line(frame, pts[i - 1], pts[i], color, thick, cv2.LINE_AA)
        if pts:
            cv2.circle(frame, pts[-1], 10, C_YELLOW, 2, cv2.LINE_AA)
            cv2.circle(frame, pts[-1], 4,  C_YELLOW, -1)

    def reset(self):
        self.trail.clear()
        self.smoothed = None




# ═══════════════════════════════════════════════════════════
#  POSE EXTRACTOR
# ═══════════════════════════════════════════════════════════

class PoseData:
    """Simple container for key pose landmarks extracted from MediaPipe results."""

    def __init__(self):
        self.valid = False
        # normalised (0-1)
        self.l_shoulder = self.r_shoulder = None
        self.l_hip      = self.r_hip      = None
        self.l_ankle    = self.r_ankle    = None
        self.l_knee     = self.r_knee     = None
        self.nose       = None
        # pixel
        self.head_y_px     = None
        self.waist_y_px    = None
        self.ankle_y_px    = None
        self.body_cx_px    = None    # horizontal centre of body
        self.shoulder_w_px = None   # pixel width of shoulders
        # Handedness: True if batsman is left-handed.
        # Detected by checking which hip/shoulder faces the stumps side.
        # In a mirrored webcam view we use the nose-to-body offset:
        # if the batsman's nose x < body_cx  → face pointing left → right-handed
        # if the batsman's nose x > body_cx  → face pointing right → left-handed
        self.is_left_handed = False

    def extract(self, pose_result, W, H):
        if not pose_result.pose_landmarks:
            self.valid = False
            return
        lm = pose_result.pose_landmarks.landmark
        self.valid = True
        # Normalised landmarks
        self.nose       = lm[mp_pose.PoseLandmark.NOSE]
        self.l_shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
        self.r_shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        self.l_hip      = lm[mp_pose.PoseLandmark.LEFT_HIP]
        self.r_hip      = lm[mp_pose.PoseLandmark.RIGHT_HIP]
        self.l_ankle    = lm[mp_pose.PoseLandmark.LEFT_ANKLE]
        self.r_ankle    = lm[mp_pose.PoseLandmark.RIGHT_ANKLE]
        self.l_knee     = lm[mp_pose.PoseLandmark.LEFT_KNEE]
        self.r_knee     = lm[mp_pose.PoseLandmark.RIGHT_KNEE]

        # Pixel conversions
        nose_y   = int(self.nose.y       * H)
        nose_x   = int(self.nose.x       * W)
        lh_y     = int(self.l_hip.y      * H)
        rh_y     = int(self.r_hip.y      * H)
        la_y     = int(self.l_ankle.y    * H)
        ra_y     = int(self.r_ankle.y    * H)
        ls_x     = int(self.l_shoulder.x * W)
        rs_x     = int(self.r_shoulder.x * W)

        self.head_y_px     = nose_y
        self.waist_y_px    = int((lh_y + rh_y) / 2)
        self.ankle_y_px    = int((la_y + ra_y) / 2)
        self.body_cx_px    = (ls_x + rs_x) // 2
        self.shoulder_w_px = abs(ls_x - rs_x)

        # ── Handedness auto-detection ──────────────────────────────────────────
        # A cricket batsman stands side-on to the bowler.  In the mirrored
        # webcam view the nose will appear to one side of the body centre:
        #   Right-handed batter → left shoulder faces bowler → nose is to the
        #     LEFT  of body centre  (nose_x < body_cx)
        #   Left-handed  batter → right shoulder faces bowler → nose is to the
        #     RIGHT of body centre  (nose_x > body_cx)
        if self.shoulder_w_px > 20:   # only decide when pose is stable
            self.is_left_handed = nose_x > self.body_cx_px


def extract_pose(pose_result, W, H):
    pd = PoseData()
    pd.extract(pose_result, W, H)
    return pd


# ═══════════════════════════════════════════════════════════
#  DECISION ENGINE
# ═══════════════════════════════════════════════════════════

class DecisionEngine:
    """
    Evaluate the ball trajectory and pose data to produce a ruling.
    Returns one of: 'LEGAL', 'WIDE', 'NO_BALL_FOOT',
                    'NO_BALL_HEIGHT', 'NO_BALL_BOUNCER'
    """

    def __init__(self):
        self.reset_delivery()

    def reset_delivery(self):
        self.delivery_started    = False
        self.ball_positions      = []   # (x, y, t) tuples during delivery
        self.bat_contact         = False

    # ── Wide Ball ──────────────────────────────────────────
    def check_wide(self, ball_positions, pose: PoseData, W, H):
        """
        - Off-side: ball x crosses the off-side boundary (away from batsman's body)
        - Leg-side: ball crosses leg-side boundary without bat contact

        Handedness is taken from pose.is_left_handed:
          Right-handed → off-side is LEFT  of body, leg-side is RIGHT
          Left-handed  → off-side is RIGHT of body, leg-side is LEFT
        """
        if not pose.valid or not ball_positions:
            return False
        cx      = pose.body_cx_px
        sw      = pose.shoulder_w_px if pose.shoulder_w_px else W // 5
        half_sw = sw / 2

        if pose.is_left_handed:
            # Left-handed: off-side is to the RIGHT, leg-side to the LEFT
            off_boundary = cx + half_sw * WIDE_OFF_FACTOR
            leg_boundary = cx - half_sw * WIDE_LEG_FACTOR
            for bx, by, _ in ball_positions:
                if bx > off_boundary:
                    return True   # off-side wide
            if not self.bat_contact:
                for bx, by, _ in ball_positions:
                    if bx < leg_boundary:
                        baty = pose.waist_y_px
                        if baty and abs(by - baty) < H * 0.40:
                            return True   # leg-side unplayed wide
        else:
            # Right-handed: off-side is to the LEFT, leg-side to the RIGHT
            off_boundary = cx - half_sw * WIDE_OFF_FACTOR
            leg_boundary = cx + half_sw * WIDE_LEG_FACTOR
            for bx, by, _ in ball_positions:
                if bx < off_boundary:
                    return True   # off-side wide
            if not self.bat_contact:
                for bx, by, _ in ball_positions:
                    if bx > leg_boundary:
                        baty = pose.waist_y_px
                        if baty and abs(by - baty) < H * 0.40:
                            return True   # leg-side unplayed wide
        return False



    # ── No Ball — Height (Full Toss above waist) ───────────
    def check_no_ball_height(self, ball_positions, pose: PoseData):
        """
        If ball reaches the batsman zone traveling ABOVE the waist
        without having bounced (no clear dip + rise in trajectory).
        """
        if not pose.valid or not ball_positions or pose.waist_y_px is None:
            return False
        waist_y = pose.waist_y_px
        # Check if ANY ball position in the batsman zone is above waist
        cx = pose.body_cx_px
        for bx, by, _ in ball_positions:
            if abs(bx - cx) < pose.shoulder_w_px * 1.5:
                if by < waist_y:   # above waist (smaller y = higher in frame)
                    if not self._ball_bounced(ball_positions):
                        return True
        return False

    def _ball_bounced(self, ball_positions):
        """Detect a bounce: trajectory has a local minimum in y (ball goes down then up)."""
        if len(ball_positions) < 6:
            return False
        ys = [p[1] for p in ball_positions]
        # Find local maximum in y (highest y value = lowest point in frame = bounce point)
        for i in range(2, len(ys) - 2):
            if ys[i] > ys[i - 1] and ys[i] > ys[i + 1]:
                return True
        return False

    # ── No Ball — Bouncer ──────────────────────────────────
    def check_bouncer(self, ball_positions, pose: PoseData):
        """
        Ball bounces AND its peak height after bouncing is above
        head/shoulder height of the batsman.
        """
        if not pose.valid or not ball_positions or pose.head_y_px is None:
            return False
        if not self._ball_bounced(ball_positions):
            return False
        head_y   = pose.head_y_px
        min_ball_y = min(p[1] for p in ball_positions)
        return min_ball_y < head_y * BOUNCER_PEAK_RATIO


# ═══════════════════════════════════════════════════════════
#  OVER / BALL TRACKER
# ═══════════════════════════════════════════════════════════

class OverTracker:
    def __init__(self):
        self.legal_balls    = 0
        self.over_number    = 1
        self.bouncer_count  = 0
        self.total_deliveries = 0   # all deliveries in over (legal + illegal)

    def record(self, ruling):
        """Update counters based on ruling. Returns True if over completes."""
        self.total_deliveries += 1
        if ruling == 'LEGAL':
            self.legal_balls += 1
        # Bouncer counting is handled separately when bouncer is LEGAL
        if self.legal_balls >= 6:
            self.over_number    += 1
            self.legal_balls    = 0
            self.bouncer_count  = 0
            self.total_deliveries = 0
            return True   # over completed
        return False

    def register_bouncer(self):
        self.bouncer_count += 1

    def bouncer_limit_exceeded(self):
        return self.bouncer_count >= MAX_BOUNCERS_PER_OVER

    def ball_display(self):
        return f"Over {self.over_number}  |  Ball {self.legal_balls}/6"


# ═══════════════════════════════════════════════════════════
#  DRAW — RULING BANNER
# ═══════════════════════════════════════════════════════════

RULING_COLOURS = {
    'LEGAL'          : C_GREEN,
    'WIDE'           : C_ORANGE,
    'NO_BALL_HEIGHT' : C_RED,
    'NO_BALL_BOUNCER': C_PURPLE,
}
RULING_LABELS = {
    'LEGAL'          : '  ✔  LEGAL DELIVERY  ',
    'WIDE'           : '  ↔  WIDE BALL  ',
    'NO_BALL_HEIGHT' : '  ⚠  NO BALL — HEIGHT (FULL TOSS)  ',
    'NO_BALL_BOUNCER': '  ⚠  NO BALL — BOUNCER LIMIT  ',
}


def draw_ruling_banner(frame, ruling, H, W):
    """Draw a large centred banner showing the ruling."""
    if ruling is None:
        return
    label  = RULING_LABELS.get(ruling, ruling)
    color  = RULING_COLOURS.get(ruling, C_WHITE)
    font   = cv2.FONT_HERSHEY_DUPLEX
    scale  = 1.2
    thick  = 3
    (tw, th), bl = cv2.getTextSize(label, font, scale, thick)
    x = (W - tw) // 2
    y = H // 2
    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (x - 24, y - th - 24),
                  (x + tw + 24, y + bl + 24),
                  (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, label, (x, y), font, scale, color, thick, cv2.LINE_AA)

    # Thumbs-up emoji for legal
    if ruling == 'LEGAL':
        tu_text = "  👍  "
        (tw2, _), _ = cv2.getTextSize(tu_text, font, 1.0, 2)
        cv2.putText(frame, tu_text, ((W - tw2) // 2, y + 60),
                    font, 1.0, C_GREEN, 2, cv2.LINE_AA)


def draw_hud(frame, tracker: OverTracker, state,
             pose: PoseData, W, H):
    """Draw the HUD: top bar, waist line, wide boundaries."""

    # ── Top HUD bar ──
    cv2.rectangle(frame, (0, 0), (W, 60), (20, 20, 20), -1)
    put_text_bg(frame, tracker.ball_display(), (10, 42),
                font_scale=0.9, fg=C_CYAN, bg=(20, 20, 20))
    mode_label = f"MODE: {state}"
    mode_x = W - 260

    if pose.valid:
        # Keep the handedness badge in the top-right corner and move the
        # mode label left only if the two badges would overlap.
        hand_label = "LEFT-HANDED" if pose.is_left_handed else "RIGHT-HANDED"
        font = cv2.FONT_HERSHEY_DUPLEX
        (hand_tw, _), _ = cv2.getTextSize(hand_label, font, 0.55, 2)
        (mode_tw, _), _ = cv2.getTextSize(mode_label, font, 0.75, 2)
        hand_x = W - hand_tw - 14
        mode_x = min(mode_x, hand_x - mode_tw - 24)
        mode_x = max(10, mode_x)

    put_text_bg(frame, mode_label, (mode_x, 42),
                font_scale=0.75, fg=C_YELLOW, bg=(20, 20, 20))
    if tracker.bouncer_count:
        put_text_bg(frame,
                    f"Bouncers: {tracker.bouncer_count}/{MAX_BOUNCERS_PER_OVER}",
                    (W // 2 - 100, 42),
                    font_scale=0.75, fg=C_ORANGE, bg=(20, 20, 20))

    # ── Batsman pose overlays ──
    if pose.valid:
        # Waist line (dashed blue)
        if pose.waist_y_px:
            draw_dashed_line(frame,
                             (0, pose.waist_y_px),
                             (W, pose.waist_y_px),
                             C_BLUE, thickness=2)
            put_text_bg(frame, "WAIST", (4, pose.waist_y_px - 6),
                        font_scale=0.55, fg=C_BLUE, bg=(20, 20, 20), padding=3)

        # Handedness badge
        hand_label = "LEFT-HANDED" if pose.is_left_handed else "RIGHT-HANDED"
        hand_x = W - cv2.getTextSize(hand_label, cv2.FONT_HERSHEY_DUPLEX, 0.55, 2)[0][0] - 14
        put_text_bg(frame, hand_label, (hand_x, 42),
                    font_scale=0.55, fg=C_LIME, bg=(20, 20, 20), padding=2)

        # Off-side / leg-side boundary lines
        # Sides depend on handedness.
        if pose.body_cx_px and pose.shoulder_w_px:
            sw      = pose.shoulder_w_px
            half_sw = sw / 2
            if pose.is_left_handed:
                # Left-handed: off-side RIGHT, leg-side LEFT
                off_bnd = int(pose.body_cx_px + half_sw * WIDE_OFF_FACTOR)
                leg_bnd = int(pose.body_cx_px - half_sw * WIDE_LEG_FACTOR)
            else:
                # Right-handed: off-side LEFT, leg-side RIGHT
                off_bnd = int(pose.body_cx_px - half_sw * WIDE_OFF_FACTOR)
                leg_bnd = int(pose.body_cx_px + half_sw * WIDE_LEG_FACTOR)

            draw_dashed_line(frame,
                             (off_bnd, 65), (off_bnd, H),
                             C_ORANGE, thickness=2)
            put_text_bg(frame, "OFF", (off_bnd + 4, 90),
                        font_scale=0.5, fg=C_ORANGE, bg=(20, 20, 20), padding=2)
            draw_dashed_line(frame,
                             (leg_bnd, 65), (leg_bnd, H),
                             C_LIME, thickness=2)
            put_text_bg(frame, "LEG", (leg_bnd + 4, 90),
                        font_scale=0.5, fg=C_LIME, bg=(20, 20, 20), padding=2)

    # ── Instructions ──
    if state == "WAITING":
        put_text_bg(frame, "Show  👍  to start delivery",
                    (W // 2 - 200, H - 30),
                    font_scale=0.85, fg=C_WHITE, bg=(40, 40, 40))


# ═══════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ═══════════════════════════════════════════════════════════

def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera: {W}×{H}")

    detector = BallDetector()
    engine   = DecisionEngine()
    tracker  = OverTracker()

    # ── State machine ──────────────────────────────────────
    # WAITING  → show thumbs-up to start a delivery
    # LIVE     → delivery in progress
    # RESULT   → show decision for RESULT_DISPLAY_SEC
    state          = "WAITING"
    delivery_start = None
    result_start   = None
    current_ruling = None
    pose_data      = PoseData()

    print("Cricket Referee Ready — Show 👍 to start a delivery.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)   # mirror for natural feel
        W = frame.shape[1]
        H = frame.shape[0]

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        now = time.time()

        # ── Pose estimation ──
        pose_result = pose_sol.process(rgb)
        if pose_result.pose_landmarks:
            mp_draw.draw_landmarks(
                frame,
                pose_result.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_draw.DrawingSpec(color=(80, 80, 80), thickness=1, circle_radius=2),
                mp_draw.DrawingSpec(color=(120, 120, 120), thickness=1))
        pose_data.extract(pose_result, W, H)

        # ── Hand detection (only in WAITING to capture thumbs-up) ──
        if state == "WAITING":
            hand_result = hands_sol.process(rgb)
            if hand_result.multi_hand_landmarks:
                for hl in hand_result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
                    if is_thumbs_up(hl):
                        state          = "LIVE"
                        delivery_start = now
                        detector.reset()
                        engine.reset_delivery()
                        print("LIVE — Delivery in progress!")
                        break

        # ── LIVE: ball tracking + decision ──
        if state == "LIVE":
            fg_mask  = bg_sub.apply(frame)
            ball_pos = detector.detect(frame, fg_mask)

            if ball_pos:
                engine.ball_positions.append((ball_pos[0], ball_pos[1], now))

            bouncer_exceeded = tracker.bouncer_limit_exceeded()

            # Auto-end delivery after DELIVERY_ACTIVE_SEC
            if now - delivery_start >= DELIVERY_ACTIVE_SEC:
                positions = engine.ball_positions

                # ── Determine ruling ──
                ruling = 'LEGAL'

                # 1. Bouncer limit
                if bouncer_exceeded and engine.check_bouncer(positions, pose_data):
                    ruling = 'NO_BALL_BOUNCER'

                # 2. Height No Ball
                elif engine.check_no_ball_height(positions, pose_data):
                    ruling = 'NO_BALL_HEIGHT'

                # 3. Wide
                elif engine.check_wide(positions, pose_data, W, H):
                    ruling = 'WIDE'

                else:
                    # Legal bouncer — register for count
                    if engine.check_bouncer(positions, pose_data):
                        tracker.register_bouncer()
                    ruling = 'LEGAL'

                current_ruling = ruling
                over_complete  = tracker.record(ruling)
                result_start   = now
                state          = "RESULT"
                print(f"  → Ruling: {ruling}  | Balls: {tracker.legal_balls}/6"
                      f"  | Bouncers: {tracker.bouncer_count}")
                if over_complete:
                    print(f"  *** OVER COMPLETE — Over {tracker.over_number - 1} done ***")

        # ── RESULT display ──
        if state == "RESULT":
            draw_ruling_banner(frame, current_ruling, H, W)
            if now - result_start >= RESULT_DISPLAY_SEC:
                state          = "WAITING"
                current_ruling = None
                engine.reset_delivery()
                detector.reset()
                print("← Ready for next delivery. Show 👍")

        # ── HUD ──
        draw_hud(frame, tracker, state, pose_data, W, H)

        cv2.imshow("Cricket Referee  —  Press Q to quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n── Session Summary ──")
    print(f"  Overs bowled : {tracker.over_number - 1}")
    print(f"  Current over : {tracker.legal_balls} legal balls")


if __name__ == "__main__":
    main()
