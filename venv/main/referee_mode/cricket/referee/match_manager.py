class MatchManager:
    """
    Tracks the match state: legal deliveries, extras, and overs.

    A legal ball is counted only once per delivery — specifically when the
    decision transitions FROM a non-legal state TO "LEGAL", preventing
    continuous per-frame noise from inflating the count.
    """

    def __init__(self):
        self.legal_balls: int = 0
        self.over_number: int = 1
        self.wides: int = 0
        self.no_balls: int = 0
        self._prev_decision: str = "WAITING"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, decision: str) -> str:
        """
        Process the current frame's decision and return a (possibly
        modified) decision string reflecting match events (e.g. over complete).

        Args:
            decision: One of "LEGAL", "WIDE", "NO BALL (WAIST HIGH)",
                      "NO BALL (BOUNCER LIMIT)", or "WAITING".

        Returns:
            str: The effective decision for this frame.
        """
        output_decision = decision

        # Only act on a *new* decision, not repeated frames of the same state
        if decision != self._prev_decision:

            if decision == "LEGAL":
                self.legal_balls += 1

                if self.legal_balls >= 6:
                    self.legal_balls = 0
                    self.over_number += 1
                    output_decision = "OVER COMPLETE"

            elif decision == "WIDE":
                self.wides += 1

            elif decision.startswith("NO BALL"):
                self.no_balls += 1

        self._prev_decision = decision
        return output_decision

    def get_score_display(self) -> str:
        """
        Returns a formatted one-line score/state string for HUD overlay.
        Example: "Over 2 | Ball 4/6 | Extras: 3 (W:1 NB:2)"
        """
        extras = self.wides + self.no_balls
        return (
            f"Over {self.over_number} | "
            f"Ball {self.legal_balls}/6 | "
            f"Extras: {extras} (W:{self.wides} NB:{self.no_balls})"
        )

    def reset(self):
        """Full reset — use between matches."""
        self.legal_balls = 0
        self.over_number = 1
        self.wides = 0
        self.no_balls = 0
        self._prev_decision = "WAITING"