from dataclasses import dataclass
from math import isfinite, sin


def adler_rhs(phi: float, a: float, b: float) -> float:
    return a - b * sin(phi)


@dataclass(frozen=True)
class AdlerModel:
    """Square-wave Adler model with angular frequencies in rad/s."""

    omega: float
    omega_b: float
    omega_l: float
    period: float

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.omega, self.omega_b, self.omega_l, self.period))):
            raise ValueError("Model parameters must be finite")
        if self.period <= 0:
            raise ValueError("The drive period must be positive")

    @property
    def drifts(self) -> tuple[float, float]:
        return self.omega + self.omega_b, self.omega - self.omega_b

    def velocity(self, phi: float, drift: float) -> float:
        return adler_rhs(phi, drift, self.omega_l)
