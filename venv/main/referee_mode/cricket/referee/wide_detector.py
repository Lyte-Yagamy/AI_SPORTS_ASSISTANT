def detect_wide(ball_x, left_shoulder_x, right_shoulder_x):
    """
    Determines whether a delivery is a wide ball.

    Cricket rule: a ball is wide if it passes so far to the side that the
    batsman cannot reach it with a normal bat swing.

    The margin is computed as half the shoulder width, approximating the
    arm-reach of the batter. This makes the threshold scale-invariant
    with respect to camera distance — no hardcoded pixel guess needed.

    Args:
        ball_x (int | None): x-pixel of detected ball centre.
        left_shoulder_x (int): x-pixel of batter's left shoulder.
        right_shoulder_x (int): x-pixel of batter's right shoulder.

    Returns:
        bool: True if wide, False otherwise.
    """
    if ball_x is None:
        return False

    # Guard against swapped / identical landmarks
    left_x  = min(left_shoulder_x, right_shoulder_x)
    right_x = max(left_shoulder_x, right_shoulder_x)

    body_width = right_x - left_x
    if body_width <= 0:
        return False

    # Margin ≈ half a body-width on each side (arm-reach approximation)
    margin = int(body_width * 0.5)

    reach_left  = left_x  - margin
    reach_right = right_x + margin

    return ball_x < reach_left or ball_x > reach_right