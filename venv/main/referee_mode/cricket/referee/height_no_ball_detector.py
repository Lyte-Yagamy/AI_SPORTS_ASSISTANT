def detect_height_no_ball(ball_y, waist_y, bounce_detected):
    """
    Detects a full-toss no-ball: the ball passes above the batter's waist
    WITHOUT having bounced (i.e. it's a full toss, not a bouncer).

    OpenCV coordinate note: y=0 is the TOP of the frame, y increases downward.
    Therefore ball_y < waist_y means the ball is ABOVE the waist — which is
    the correct condition for a waist-high full-toss no-ball.

    Args:
        ball_y (int | None): Vertical pixel position of the ball centre.
        waist_y (int): Vertical pixel position of the batter's waist line.
        bounce_detected (bool): True if the ball has already bounced this delivery.

    Returns:
        bool: True if this is a height no-ball (full toss above waist), else False.
    """
    if ball_y is None:
        return False

    # Only call it a no-ball if the ball has NOT bounced (i.e. full toss)
    # AND the ball is above the batter's waist.
    if not bounce_detected and ball_y < waist_y:
        return True

    return False