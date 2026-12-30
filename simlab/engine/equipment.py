"""Generic effective contact parameters, NOT commercial rubber measurements."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Equipment:
    restitution: float = .75
    friction: float = .5
    name: str = "uncalibrated generic"
    def __post_init__(self):
        if not 0 <= self.restitution <= 1 or self.friction < 0:
            raise ValueError("Invalid contact coefficients")
