from dataclasses import dataclass
from math import isfinite, sin

from models.adler import AdlerModel, adler_rhs


def biharmonic_rhs(phi: float, a: float, b: float, c: float) -> float:
    return adler_rhs(phi, a, b) - c * sin(2 * phi)


@dataclass(frozen=True)
class BiharmonicModel(AdlerModel):
    omega_2: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isfinite(self.omega_2):
            raise ValueError("The second harmonic must be finite")

    def velocity(self, phi: float, drift: float) -> float:
        return biharmonic_rhs(phi, drift, self.omega_l, self.omega_2)
