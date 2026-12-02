"""Model-family-independent pieces shared by the MDP transition work.

Extracted from PR #9 (explainable/predictive families) so the MDP model, its
feature studies and the special-teams models do not depend on either family:

- ``rules``: NFL rules adapter that turns a play outcome into the next game state
- ``plays``: play-by-play outcome labels (event, enforced gain bin) and support
- ``presnap``: personnel token parsing
- ``chronology``: ``order_sequence`` play ordering
- ``clock_evidence``: game-clock labels on clock-stopping plays
- ``live_time``: timestamp live-play seconds, dead-ball clock state, ``timeout_before``
- ``evaluation``: season split and game-clustered paired bootstrap
- ``field_goal``: monotone distance spline for field-goal make probability
"""
