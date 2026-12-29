"""Reward is calculated once per transition from actual route progress."""
from dataclasses import dataclass

@dataclass(frozen=True)
class RewardBreakdown:
    progress: float
    time: float
    lateral: float
    failure: float
    success: float

    @property
    def total(self):
        return self.progress + self.time + self.lateral + self.failure + self.success

    def as_dict(self):
        return {
            'progress': self.progress, 'time': self.time,
            'lateral': self.lateral, 'failure': self.failure, 'success': self.success
        }


def transition_reward(progress_m: float, lateral_m: float, *, collision=False,
                      stalled=False, success=False) -> RewardBreakdown:
    """Signed arclength gain prevents standing still, reversing, spinning
    or moving fast in the wrong direction from collecting speed rewards.
    The penalty for elapsed time is small relative to valid forward travel.
    """
    return RewardBreakdown(
        progress=float(progress_m),
        time=-0.02,
        lateral=-0.008*min(abs(float(lateral_m)), 2.0),
        failure=-10.0 if collision else (-5.0 if stalled else 0.0),
        success=15.0 if success and not collision else 0.0,
    )
