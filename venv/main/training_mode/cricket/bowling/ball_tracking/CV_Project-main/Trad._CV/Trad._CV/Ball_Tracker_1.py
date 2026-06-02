import cv2
import numpy as np
import imutils
import os
import sys
import re
import shutil
from scipy.interpolate import CubicSpline

# Change working directory to the script's directory to handle relative paths correctly
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Open video file
video_path ='bilal_2_v1.mp4'

print(f"Processing video: {video_path}")
cap = cv2.VideoCapture(video_path)
cnt = 0
video_fps = cap.get(cv2.CAP_PROP_FPS) or 20

# Check if video opened successfully
if not cap.isOpened():
    print(f"Error opening video stream or file: {video_path}")
    sys.exit(1)

# Ensure 'Frame' and 'Frame_b' directories are clean and exist before running
for directory in ['Frame/', 'Frame_b/']:
    if os.path.exists(directory):
        try:
            shutil.rmtree(directory)
        except Exception as e:
            print(f"Warning: could not clean directory {directory}: {e}")
    os.makedirs(directory, exist_ok=True)

# Loop through video frames
show_window = True
while cap.isOpened():
    ret, frame = cap.read()
    if ret == True:
        roi = frame

        if show_window:
            try:
                cv2.imshow("image", roi)
                if cv2.waitKey(50) & 0xFF == ord('q'):
                    break
            except cv2.error:
                print("Running in headless/unsupported display environment. Skipping visual rendering...")
                show_window = False

        cv2.imwrite('Frame/' + str(cnt) + '.png', roi)
        cnt = cnt + 1
    else:
        break

cv2.destroyAllWindows()

# Read and sort frames
frames = os.listdir('Frame/')
frames.sort(key=lambda f: int(re.sub(r'\D', '', f)))

images = []
trajectory_points = []
radius_points = []
width_height = []

# ─────────────────────────────────────────────────────────────────────────────
# DETECTION PARAMETERS – tuned for a RED CRICKET BALL
# ─────────────────────────────────────────────────────────────────────────────
# HSV ranges: high-saturation reds only (rejects skin, wood, clothing)
LOWER_RED1 = np.array([0, 150, 70])
UPPER_RED1 = np.array([8, 255, 255])
LOWER_RED2 = np.array([165, 150, 70])
UPPER_RED2 = np.array([180, 255, 255])

# Morphological kernel for cleaning the mask
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Blob geometry thresholds
MIN_CIRCULARITY = 0.55   # cricket ball is round; heads/fists are less circular
MIN_AREA = 40            # reject tiny noise specks
MAX_AREA = 5000          # reject large blobs (heads, torsos, etc.)
MIN_RADIUS = 3           # reject sub-pixel noise
MAX_RADIUS = 45          # a cricket ball in broadcast footage is small

# Temporal consistency – max pixel jump between consecutive detections
MAX_JUMP_PX = 250        # reject if the "ball" teleports across the frame

# ─────────────────────────────────────────────────────────────────────────────
# Loop through frames and detect ball
# ─────────────────────────────────────────────────────────────────────────────
for frame_filename in frames:
    frame_path = os.path.join('Frame/', frame_filename)
    img = cv2.imread(frame_path)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # --- Build red mask with tight saturation to exclude skin tones ---
    mask1 = cv2.inRange(hsv, LOWER_RED1, UPPER_RED1)
    mask2 = cv2.inRange(hsv, LOWER_RED2, UPPER_RED2)
    full_mask = cv2.add(mask1, mask2)

    # --- Morphological cleanup: remove noise, fill small gaps ---
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_OPEN, MORPH_KERNEL, iterations=2)
    full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, MORPH_KERNEL, iterations=2)

    # --- Optional Gaussian blur to smooth contour edges ---
    full_mask = cv2.GaussianBlur(full_mask, (5, 5), 0)
    _, full_mask = cv2.threshold(full_mask, 127, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detectedCircles = []
    image = img.copy()

    for c in contours:
        blobArea = cv2.contourArea(c)
        blobPerimeter = cv2.arcLength(c, True)

        if blobPerimeter == 0:
            continue

        blobCircularity = (4 * np.pi * blobArea) / (blobPerimeter ** 2)

        (x, y), radius = cv2.minEnclosingCircle(c)
        center = (int(x), int(y))
        radius_val = int(radius)

        # --- Strict filtering ---
        if (blobCircularity >= MIN_CIRCULARITY
                and MIN_AREA <= blobArea <= MAX_AREA
                and MIN_RADIUS <= radius_val <= MAX_RADIUS):

            # Extra check: how well does the contour fill its enclosing circle?
            enclosing_area = np.pi * radius ** 2
            fill_ratio = blobArea / enclosing_area if enclosing_area > 0 else 0
            if fill_ratio >= 0.35:   # real ball fills its bounding circle well
                detectedCircles.append([center, radius_val, blobArea, blobCircularity, fill_ratio])

    # --- Pick the best candidate ---
    if len(detectedCircles) > 0:
        # If we already have trajectory history, prefer the candidate closest to
        # the predicted next position (simple linear extrapolation).
        if len(trajectory_points) >= 2:
            prev = np.array(trajectory_points[-1])
            prev2 = np.array(trajectory_points[-2])
            predicted = prev + (prev - prev2)  # linear extrapolation

            # Score = circularity × fill_ratio / (1 + distance_to_predicted)
            def candidate_score(blob):
                dist = np.linalg.norm(np.array(blob[0]) - predicted)
                if dist > MAX_JUMP_PX:
                    return -1  # too far – certainly not the ball
                return blob[3] * blob[4] / (1.0 + dist * 0.01)

            scored = [(candidate_score(b), b) for b in detectedCircles]
            scored = [(s, b) for s, b in scored if s > 0]
            if scored:
                best = max(scored, key=lambda x: x[0])[1]
            else:
                best = None
        elif len(trajectory_points) == 1:
            # Only one prior point – just reject huge jumps
            prev = np.array(trajectory_points[-1])
            nearby = [b for b in detectedCircles
                      if np.linalg.norm(np.array(b[0]) - prev) <= MAX_JUMP_PX]
            if nearby:
                best = max(nearby, key=lambda b: b[3] * b[4])
            else:
                # First big jump – take the most circular blob as a fresh start
                best = max(detectedCircles, key=lambda b: b[3] * b[4])
        else:
            # First frame – pick highest circularity × fill_ratio
            best = max(detectedCircles, key=lambda b: b[3] * b[4])

        if best is not None:
            best_center, best_radius, best_area, best_circ, best_fill = best
            w, h = 4 * best_radius, 4 * best_radius
            color = (255, 0, 0)
            x, y = best_center
            cv2.circle(image, best_center, best_radius, color, 2)
            cv2.rectangle(image, (x - w // 2, y - h // 2),
                          (x + w // 2, y + h // 2), (0, 0, 255), 3)
            trajectory_points.append(best_center)
            radius_points.append(best_radius)
            width_height.append([w, h])
            images.append(image)
        else:
            images.append(image)
    else:
        images.append(image)

# ─────────────────────────────────────────────────────────────────────────────
# TRAJECTORY CLEANUP – remove outlier spikes
# ─────────────────────────────────────────────────────────────────────────────
# A "spike" is a point that is far from BOTH its predecessor and successor.
# We keep only points that sit close to at least one neighbour.

def clean_trajectory(pts, max_neighbour_dist=None):
    """
    Remove outlier points that create spikes in the trajectory.
    A point is kept if it is within `max_neighbour_dist` pixels of at least
    one of its immediate neighbours.  If max_neighbour_dist is None it is
    set automatically to 2× the median inter-point distance.
    """
    if len(pts) < 4:
        return pts

    # Compute all inter-point distances
    dists = [np.linalg.norm(np.array(pts[i]) - np.array(pts[i - 1]))
             for i in range(1, len(pts))]

    if max_neighbour_dist is None:
        median_d = float(np.median(dists))
        max_neighbour_dist = max(median_d * 2.5, 30)  # at least 30 px

    cleaned = [pts[0]]  # always keep the first point

    for i in range(1, len(pts) - 1):
        d_prev = np.linalg.norm(np.array(pts[i]) - np.array(pts[i - 1]))
        d_next = np.linalg.norm(np.array(pts[i]) - np.array(pts[i + 1]))
        # Keep if close to at least one neighbour
        if d_prev <= max_neighbour_dist or d_next <= max_neighbour_dist:
            cleaned.append(pts[i])

    cleaned.append(pts[-1])  # always keep the last point

    # Second pass: remove any remaining isolated jumps
    if len(cleaned) >= 4:
        dists2 = [np.linalg.norm(np.array(cleaned[i]) - np.array(cleaned[i - 1]))
                  for i in range(1, len(cleaned))]
        median_d2 = float(np.median(dists2))
        threshold2 = max(median_d2 * 3.0, 40)
        final = [cleaned[0]]
        for i in range(1, len(cleaned) - 1):
            d_prev = np.linalg.norm(np.array(cleaned[i]) - np.array(cleaned[i - 1]))
            d_next = np.linalg.norm(np.array(cleaned[i]) - np.array(cleaned[i + 1]))
            if d_prev <= threshold2 or d_next <= threshold2:
                final.append(cleaned[i])
        final.append(cleaned[-1])
        cleaned = final

    return cleaned

if len(trajectory_points) >= 4:
    original_count = len(trajectory_points)
    trajectory_points = clean_trajectory(trajectory_points)
    removed = original_count - len(trajectory_points)
    if removed > 0:
        print(f"Trajectory cleanup: removed {removed} outlier point(s), "
              f"{len(trajectory_points)} points remain.")

# Save processed frames
output_directory = 'Frame_b/'
os.makedirs(output_directory, exist_ok=True)
for i in range(len(images)):
    cv2.imwrite(os.path.join(output_directory, f'processed_frame_{i}.png'), images[i])


# ─────────────────────────────────────────────────────────────────────────────
# DELIVERY SCORING SYSTEM
# ─────────────────────────────────────────────────────────────────────────────

def detect_pitch_point(points):
    """
    Detect the bounce / pitch point where the ball hits the ground.
    Looks for the vertex where y stops increasing and starts decreasing
    (ball descends then rises after bouncing).
    Returns (index, (x, y)) or None.
    """
    if len(points) < 5:
        return None

    ys = np.array([p[1] for p in points], dtype=float)
    dy = np.diff(ys)

    # Sign change positive→negative means ball was going down, now going up
    bounce_candidates = []
    for i in range(1, len(dy)):
        if dy[i - 1] > 0 and dy[i] < 0:
            bounce_candidates.append(i)

    if bounce_candidates:
        best = max(bounce_candidates, key=lambda idx: ys[idx])
        if 2 <= best <= len(points) - 3:
            return (best, points[best])

    # Fallback: maximum y (lowest screen point) as pitch point
    max_y_idx = int(np.argmax(ys))
    if 2 <= max_y_idx <= len(points) - 3:
        return (max_y_idx, points[max_y_idx])

    return None


def score_line(points, frame_width):
    """Score bowling line (0-10) based on x-position at the batting end."""
    if len(points) < 2:
        return 5.0, "Unknown"

    n = max(3, len(points) // 4)
    end_x = np.mean([p[0] for p in points[-n:]])
    center_x = frame_width / 2.0
    offset = abs(end_x - center_x) / (frame_width / 2.0)
    side = "Off" if end_x > center_x else "Leg"

    if   offset < 0.02: score, zone = 7.0, "Middle Stump"
    elif offset < 0.10: score, zone = 9.5, f"{side} Stump"
    elif offset < 0.20: score, zone = 8.0, f"Outside {side}"
    elif offset < 0.35: score, zone = 5.5, f"Wide {side}"
    else:                score, zone = 3.0, f"Very Wide {side}"

    if side == "Off" and score >= 7:
        score = min(10.0, score + 0.5)

    return round(score, 1), zone


def score_length(points, frame_height, pitch_point=None):
    """Score bowling length (0-10) based on where the ball pitches."""
    if pitch_point is not None:
        pitch_y = pitch_point[1][1]
    elif len(points) >= 3:
        pitch_y = max(p[1] for p in points)
    else:
        return 5.0, "Unknown"

    ratio = pitch_y / frame_height

    if   ratio < 0.25: score, length = 3.0, "Short / Bouncer"
    elif ratio < 0.40: score, length = 7.5, "Back of Length"
    elif ratio < 0.60: score, length = 10.0, "Good Length"
    elif ratio < 0.75: score, length = 6.0, "Full"
    elif ratio < 0.88: score, length = 8.5, "Yorker"
    else:               score, length = 2.5, "Full Toss"

    return round(score, 1), length


def score_swing(points):
    """Score lateral movement (0-10) – max deviation from a straight line."""
    if len(points) < 4:
        return 0.0, "No Data"

    start = np.array(points[0], dtype=float)
    end   = np.array(points[-1], dtype=float)
    line_vec = end - start
    line_len = np.linalg.norm(line_vec)
    if line_len < 1:
        return 0.0, "No Movement"

    line_unit = line_vec / line_len
    devs = []
    for p in points:
        v = np.array(p, dtype=float) - start
        perp = v - np.dot(v, line_unit) * line_unit
        devs.append(np.linalg.norm(perp))

    ratio = max(devs) / line_len

    if   ratio < 0.01: return 2.0,  "Straight"
    elif ratio < 0.03: return 5.0,  "Slight Movement"
    elif ratio < 0.06: return 7.5,  "Good Swing"
    elif ratio < 0.10: return 9.0,  "Heavy Swing"
    elif ratio < 0.15: return 10.0, "Prodigious Swing"
    else:              return 8.0,  "Extreme Movement"


def score_speed(points, fps=20):
    """Score delivery speed (0-10) from avg displacement per frame."""
    if len(points) < 2:
        return 5.0, "Unknown"

    disps = [np.linalg.norm(np.array(points[i]) - np.array(points[i - 1]))
             for i in range(1, len(points))]
    pps = np.mean(disps) * fps

    if   pps < 50:  return 3.0, "Slow"
    elif pps < 100: return 5.0, "Medium"
    elif pps < 200: return 6.5, "Medium-Fast"
    elif pps < 350: return 7.5, "Fast"
    elif pps < 500: return 8.5, "Express"
    else:           return 9.5, "Thunderbolt"


def score_consistency(points):
    """Score trajectory smoothness (0-10) from angular jitter."""
    if len(points) < 5:
        return 7.0, "Insufficient Data"

    angles = []
    for i in range(1, len(points) - 1):
        v1 = np.array(points[i], dtype=float) - np.array(points[i - 1], dtype=float)
        v2 = np.array(points[i + 1], dtype=float) - np.array(points[i], dtype=float)
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 > 0 and l2 > 0:
            cos_a = np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0)
            angles.append(np.degrees(np.arccos(cos_a)))

    if not angles:
        return 7.0, "Insufficient Data"

    avg = np.mean(angles)
    if   avg < 5:  return 10.0, "Very Smooth"
    elif avg < 15: return 8.5,  "Smooth"
    elif avg < 30: return 7.0,  "Moderate"
    elif avg < 50: return 5.0,  "Inconsistent"
    else:          return 3.0,  "Erratic"


def compute_delivery_score(points, frame_w, frame_h, fps=20):
    """Compute all individual scores and the weighted composite."""
    pitch_pt = detect_pitch_point(points)
    line_s   = score_line(points, frame_w)
    length_s = score_length(points, frame_h, pitch_pt)
    swing_s  = score_swing(points)
    speed_s  = score_speed(points, fps)
    cons_s   = score_consistency(points)

    composite = (line_s[0] * 0.30 + length_s[0] * 0.30 +
                 swing_s[0] * 0.20 + speed_s[0] * 0.10 + cons_s[0] * 0.10)

    if   composite >= 9.0: grade = "S  (World Class)"
    elif composite >= 8.0: grade = "A  (Excellent)"
    elif composite >= 7.0: grade = "B+ (Very Good)"
    elif composite >= 6.0: grade = "B  (Good)"
    elif composite >= 5.0: grade = "C  (Average)"
    elif composite >= 4.0: grade = "D  (Below Avg)"
    else:                   grade = "F  (Poor)"

    return {
        'line': line_s, 'length': length_s, 'swing': swing_s,
        'speed': speed_s, 'consistency': cons_s,
        'composite': round(composite, 1), 'grade': grade,
        'pitch_point': pitch_pt,
    }


def draw_scorecard_overlay(img, scores):
    """Draw a premium semi-transparent scorecard panel on the image."""
    h, w = img.shape[:2]

    # Panel size & position (top-right)
    pw, ph = 340, 340
    margin = 15
    px = max(5, w - pw - margin)
    py = margin

    # ── Semi-transparent background ──
    overlay = img.copy()
    cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.82, img, 0.18, 0, img)

    # Accent border
    cv2.rectangle(img, (px, py), (px + pw, py + ph),
                  (0, 140, 255), 2, cv2.LINE_AA)

    # ── Header ──
    cv2.putText(img, "DELIVERY SCORECARD", (px + 40, py + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 210, 255), 2, cv2.LINE_AA)
    cv2.line(img, (px + 10, py + 38), (px + pw - 10, py + 38),
             (0, 140, 255), 1, cv2.LINE_AA)

    # ── Score rows ──
    entries = [
        ("Line",        scores['line'][0],        scores['line'][1]),
        ("Length",       scores['length'][0],      scores['length'][1]),
        ("Swing",       scores['swing'][0],        scores['swing'][1]),
        ("Speed",       scores['speed'][0],        scores['speed'][1]),
        ("Consistency", scores['consistency'][0],  scores['consistency'][1]),
    ]

    y = py + 64
    gap = 44

    for label, sc, desc in entries:
        # Colour by score
        if   sc >= 8: bc = (0, 210, 0)
        elif sc >= 6: bc = (0, 200, 255)
        elif sc >= 4: bc = (0, 140, 255)
        else:         bc = (0, 0, 210)

        cv2.putText(img, f"{label}:", (px + 12, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)

        bx, bw, bh = px + 130, 125, 14
        cv2.rectangle(img, (bx, y - 12), (bx + bw, y + 2),
                      (55, 55, 55), -1)
        fw = int(bw * sc / 10.0)
        if fw > 0:
            cv2.rectangle(img, (bx, y - 12), (bx + fw, y + 2), bc, -1)

        cv2.putText(img, f"{sc}/10", (bx + bw + 8, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, desc, (px + 12, y + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (140, 140, 140), 1, cv2.LINE_AA)
        y += gap

    # ── Divider ──
    y += 2
    cv2.line(img, (px + 10, y - 12), (px + pw - 10, y - 12),
             (0, 140, 255), 1, cv2.LINE_AA)

    # ── Composite score & grade ──
    comp = scores['composite']
    cc = (0, 255, 100) if comp >= 8 else (0, 220, 255) if comp >= 6 else (0, 100, 255)
    cv2.putText(img, f"OVERALL: {comp}/10", (px + 12, y + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, cc, 2, cv2.LINE_AA)
    cv2.putText(img, f"Grade: {scores['grade']}", (px + 12, y + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 200, 200), 1, cv2.LINE_AA)

    # ── Mark pitch point on the trajectory ──
    pp = scores.get('pitch_point')
    if pp is not None:
        pt = pp[1]
        cv2.drawMarker(img, pt, (0, 255, 255), cv2.MARKER_DIAMOND,
                       18, 2, cv2.LINE_AA)
        cv2.putText(img, "Pitch", (pt[0] + 12, pt[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1, cv2.LINE_AA)

    return img


# ─────────────────────────────────────────────────────────────────────────────
# SMOOTH 3D TUBE TRAJECTORY DRAWING
# ─────────────────────────────────────────────────────────────────────────────

def smooth_trajectory(points, num_samples=500):
    """
    Fit a cubic spline through the detected trajectory points and return
    a dense list of (x, y) tuples that form a smooth curve.
    
    Duplicate x values are removed by averaging their y values, because
    CubicSpline requires strictly increasing x.
    """
    if len(points) < 4:
        return points  # not enough points to fit a spline

    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)

    # Remove duplicate x values (keep average y for each unique x)
    unique_x, inverse = np.unique(xs, return_inverse=True)
    unique_y = np.zeros_like(unique_x)
    counts = np.zeros_like(unique_x)
    for i, idx in enumerate(inverse):
        unique_y[idx] += ys[i]
        counts[idx] += 1
    unique_y /= counts

    if len(unique_x) < 4:
        return points

    # Fit cubic spline on unique, sorted x values
    cs = CubicSpline(unique_x, unique_y)

    x_new = np.linspace(unique_x[0], unique_x[-1], num_samples)
    y_new = cs(x_new)

    return [(int(round(x)), int(round(y))) for x, y in zip(x_new, y_new)]


def draw_3d_tube_trajectory(img, points, tube_radius=7):
    """
    Draw a smooth, glossy 3D tube along `points`.

    Layers (back to front):
      1. Dark shadow/outline  – gives depth separation from background
      2. Deep red tube body   – the main cylindrical surface
      3. Mid-red highlight    – side catch-light, offset (-1,-1)
      4. Bright specular core – top-of-tube gleam, offset (-2,-2)
      5. Thin white rim light – crisp bright edge, offset (-3,-3)
    """
    if len(points) < 2:
        return img

    shadow_color   = (20,  20,  80)   # very dark burgundy (BGR)
    body_color     = (30,  30, 180)   # rich red
    mid_color      = (80,  80, 220)   # lighter red
    spec_color     = (160, 160, 255)  # pink-white specular
    rim_color      = (220, 220, 255)  # near-white rim

    r = tube_radius

    # Layer 1 – shadow / outer edge
    for i in range(len(points) - 1):
        cv2.line(img, points[i], points[i+1], shadow_color, r * 2 + 4, cv2.LINE_AA)

    # Layer 2 – main body
    for i in range(len(points) - 1):
        cv2.line(img, points[i], points[i+1], body_color, r * 2, cv2.LINE_AA)

    # Layer 3 – mid highlight
    off3 = 1
    for i in range(len(points) - 1):
        p1 = (points[i][0] - off3,   points[i][1] - off3)
        p2 = (points[i+1][0] - off3, points[i+1][1] - off3)
        cv2.line(img, p1, p2, mid_color, r, cv2.LINE_AA)

    # Layer 4 – specular streak
    off4 = 2
    for i in range(len(points) - 1):
        p1 = (points[i][0] - off4,   points[i][1] - off4)
        p2 = (points[i+1][0] - off4, points[i+1][1] - off4)
        cv2.line(img, p1, p2, spec_color, max(r - 2, 2), cv2.LINE_AA)

    # Layer 5 – rim-light / white core
    off5 = 3
    for i in range(len(points) - 1):
        p1 = (points[i][0] - off5,   points[i][1] - off5)
        p2 = (points[i+1][0] - off5, points[i+1][1] - off5)
        cv2.line(img, p1, p2, rim_color, max(r - 4, 1), cv2.LINE_AA)

    return img


def draw_3d_sphere(img, center, max_radius):
    """Draw a glossy sphere cap at trajectory endpoints."""
    r = max_radius
    cv2.circle(img, center, r,                     (15,  15,  70),  -1, cv2.LINE_AA)  # shadow
    cv2.circle(img, center, int(r * 0.85),         (30,  30, 170),  -1, cv2.LINE_AA)  # body
    high = (center[0] - int(r * 0.15), center[1] - int(r * 0.15))
    cv2.circle(img, high,   int(r * 0.45),         (100, 100, 255), -1, cv2.LINE_AA)  # highlight
    spec = (center[0] - int(r * 0.28), center[1] - int(r * 0.28))
    cv2.circle(img, spec,   int(r * 0.18),         (230, 230, 255), -1, cv2.LINE_AA)  # specular dot


# Build trajectory image
if len(images) > 0:
    trajectory_img = images[-1].copy()

    if len(trajectory_points) > 3:
        # Generate smooth spline curve through all detected ball positions
        smooth_pts = smooth_trajectory(trajectory_points, num_samples=600)

        # Draw the glossy 3D tube along the smooth curve
        draw_3d_tube_trajectory(trajectory_img, smooth_pts, tube_radius=7)

        # Cap endpoints with 3D spheres
        draw_3d_sphere(trajectory_img, smooth_pts[0],  9)
        draw_3d_sphere(trajectory_img, smooth_pts[-1], 9)

        # Labels
        cv2.putText(trajectory_img, "Start",
                    (smooth_pts[0][0] + 12, smooth_pts[0][1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(trajectory_img, "End",
                    (smooth_pts[-1][0] + 12, smooth_pts[-1][1] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1, cv2.LINE_AA)

    elif len(trajectory_points) > 1:
        # Fallback: draw raw points as tube (too few for spline)
        draw_3d_tube_trajectory(trajectory_img, trajectory_points, tube_radius=7)

    # ── Compute & overlay delivery scorecard ──
    img_h, img_w = trajectory_img.shape[:2]
    if len(trajectory_points) >= 4:
        scores = compute_delivery_score(trajectory_points, img_w, img_h,
                                        fps=video_fps)

        # Print scorecard to console
        print("\n" + "=" * 55)
        print("          DELIVERY SCORECARD")
        print("=" * 55)
        print(f"  Line:         {scores['line'][0]:>5}/10   ({scores['line'][1]})")
        print(f"  Length:       {scores['length'][0]:>5}/10   ({scores['length'][1]})")
        print(f"  Swing:        {scores['swing'][0]:>5}/10   ({scores['swing'][1]})")
        print(f"  Speed:        {scores['speed'][0]:>5}/10   ({scores['speed'][1]})")
        print(f"  Consistency:  {scores['consistency'][0]:>5}/10   ({scores['consistency'][1]})")
        print("-" * 55)
        print(f"  OVERALL:      {scores['composite']:>5}/10")
        print(f"  Grade:        {scores['grade']}")
        if scores['pitch_point']:
            pt = scores['pitch_point'][1]
            print(f"  Pitch Point:  ({pt[0]}, {pt[1]})")
        print("=" * 55 + "\n")
    else:
        print("Not enough trajectory points to compute delivery score.")

    cv2.imwrite('tracked_bowl_image.png', trajectory_img)
    print("Saved tracked trajectory image (with scorecard) as tracked_bowl_image.png")


# ─────────────────────────────────────────────────────────────────────────────
# ALSO draw the smooth trajectory on EVERY processed frame (for the output video)
# ─────────────────────────────────────────────────────────────────────────────

if len(trajectory_points) > 3:
    smooth_pts_all = smooth_trajectory(trajectory_points, num_samples=600)

    # Re-read and overwrite Frame_b frames with accumulating trajectory
    # We only draw points up to what the ball has travelled so far in each frame.
    # We map frame index → number of trajectory points visible at that frame.
    frame_files = sorted(os.listdir(output_directory),
                         key=lambda f: int(re.sub(r'\D', '', f)))

    traj_frame_indices = []   # which frame index each trajectory point came from
    tp_idx = 0
    for fi, fname in enumerate(frame_files):
        img_f = cv2.imread(os.path.join(output_directory, fname))
        # Nothing to draw yet
        if tp_idx < len(trajectory_points) and fi > 0:
            visible = smooth_trajectory(trajectory_points[:tp_idx + 1],
                                        num_samples=max(4, tp_idx * 10))
            if len(visible) > 1:
                draw_3d_tube_trajectory(img_f, visible, tube_radius=6)
                draw_3d_sphere(img_f, visible[0], 8)
                draw_3d_sphere(img_f, visible[-1], 8)
            cv2.imwrite(os.path.join(output_directory, fname), img_f)
        tp_idx = min(tp_idx + 1, len(trajectory_points) - 1)


# ─────────────────────────────────────────────────────────────────────────────
# Create output video
# ─────────────────────────────────────────────────────────────────────────────

frames_out = os.listdir(output_directory)
frames_out.sort(key=lambda f: int(re.sub(r'\D', '', f)))
frame_array = []

if len(frames_out) > 0:
    first_img = cv2.imread(os.path.join(output_directory, frames_out[0]))
    height, width, layers = first_img.shape
    size = (width, height)
else:
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size   = (width, height)

for fname in frames_out:
    img = cv2.imread(os.path.join(output_directory, fname))
    frame_array.append(img)

output_video_name = os.path.splitext(os.path.basename(video_path))[0] + '_with_bounding_boxes.mp4'
out = cv2.VideoWriter(output_video_name, cv2.VideoWriter_fourcc(*'mp4v'), 20, size)
for frame in frame_array:
    out.write(frame)
out.release()

print(f"Successfully processed {len(frame_array)} frames. Output saved to: {output_video_name}")
