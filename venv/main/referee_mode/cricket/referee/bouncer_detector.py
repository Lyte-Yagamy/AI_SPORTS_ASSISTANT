class BouncerTracker:
    """
    Tracks the vertical trajectory of the ball to detect bouncers.

    A bouncer is a delivery that bounces and rises above shoulder level.
    Under ICC rules, a bowler may bowl at most 2 bouncers per over.
    A third (or more) bouncer in the same over is a no-ball.

    Coordinate note: In OpenCV, y increases downward. A bounce is a local
    MINIMUM in y (the ball reaches its lowest physical point = highest y,
    then comes back up = lower y values again). We detect a bounce as a
    point where ball_y[-2] is a local maximum (larger than neighbours):
        ball_history[-3] < ball_history[-2] > ball_history[-1]
    """

    def __init__(self):
        self.ball_history: list[int] = []
        self.bouncer_count: int = 0
        self.bounce_detected_this_delivery: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, ball_y, left_shoulder_y, right_shoulder_y):
        """
        Feed the current ball y-position and shoulder y-positions.

        Args:
            ball_y (int | None): Current vertical ball pixel position.
            left_shoulder_y (int): Left shoulder pixel y.
            right_shoulder_y (int): Right shoulder pixel y.

        Returns:
            bool: True if this delivery is now a bouncer no-ball (3rd+ bouncer).
        """
        if ball_y is not None:
            self.ball_history.append(ball_y)

        # Keep a rolling window of the last 10 frames
        if len(self.ball_history) > 10:
            self.ball_history.pop(0)

        bounce_just_detected = self._detect_bounce()

        if bounce_just_detected:
            self.bounce_detected_this_delivery = True

        # Average shoulder y for a more robust head-height reference
        shoulder_y = int((left_shoulder_y + right_shoulder_y) / 2)

        # A bouncer = ball bounced AND (after bouncing) rises above shoulder level
        if bounce_just_detected and ball_y is not None and ball_y < shoulder_y:
            self.bouncer_count += 1

        # 3rd+ bouncer in the over → no-ball
        if self.bouncer_count > 2:
            return True

        return False

    @property
    def bounce_detected(self) -> bool:
        """True if the ball has bounced at any point in the current delivery."""
        return self.bounce_detected_this_delivery

    def reset_delivery(self):
        """
        Call this at the START of each new delivery to clear per-delivery state.
        The bouncer_count accumulates across the over; clear it with reset_over().
        """
        self.ball_history.clear()
        self.bounce_detected_this_delivery = False

    def reset_over(self):
        """Call this at the start of a new over to reset the bouncer allowance."""
        self.ball_history.clear()
        self.bouncer_count = 0
        self.bounce_detected_this_delivery = False

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_bounce(self) -> bool:
        """
        Detects a local maximum in pixel-y history (= physical bounce point).

        In pixel coords, y increases downward. The ball falling to the pitch
        has increasing y values; after bouncing y values decrease again.
        So a bounce is: history[-3] < history[-2] > history[-1]
        """
        if len(self.ball_history) < 3:
            return False

        prev, peak, curr = (
            self.ball_history[-3],
            self.ball_history[-2],
            self.ball_history[-1],
        )
        return peak > prev and peak > curr