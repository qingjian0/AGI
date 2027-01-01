"""Training-only feedback controller for retaining old code while learning new code.

This controller changes the loss weight, not the model, sampled examples,
optimizer, or number of gradient evaluations. No held-out loss is consulted.
"""
import math
from dataclasses import dataclass


@dataclass
class RetentionWeight:
    """Projected integral controller on a moving average of old-task loss."""
    target: float
    weight: float = .25
    average: float | None = None
    rate: float = .1
    ceiling: float = 2.0

    def __post_init__(self):
        if not math.isfinite(self.target) or self.target <= 0:
            raise ValueError("target must be finite positive")
        if not 0 < self.rate <= 1 or not .25 <= self.weight <= self.ceiling:
            raise ValueError("invalid rate or bounds")
        self.average = self.target

    def observe(self, old_loss: float) -> float:
        if not math.isfinite(old_loss) or old_loss < 0:
            raise ValueError("invalid training loss")
        self.average = .9 * self.average + .1 * old_loss
        # Dimensionless error prevents CE scale changes driving the controller.
        error = self.average / self.target - 1
        self.weight = min(self.ceiling, max(.25, self.weight + self.rate * error))
        return self.weight
