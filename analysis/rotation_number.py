from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, tau


@dataclass(frozen=True)
class RotationResult:
    rho: float
    phase: float


def rotation_number(
    advance: Callable[[float], float],
    periods: int,
    transient: int = 0,
    phi0: float = 0.0,
) -> RotationResult:
    """Estimate signed turns per drive period from a lifted Poincare map."""
    if periods <= 0 or transient < 0:
        raise ValueError("Use a positive number of periods and a nonnegative transient")
    phase = phi0 % tau
    turns = 0
    initial_phase = phase
    for index in range(transient + periods):
        if index == transient:
            initial_phase = phase
            turns = 0
        end = advance(phase)
        wraps, phase = divmod(end, tau)
        turns += int(wraps)
    return RotationResult((turns + (phase - initial_phase) / tau) / periods, phase)


def attracting_lock(
    advance: Callable[[float], float],
    result: RotationResult,
    max_denominator: int,
    phase_tol: float = 1e-7,
) -> Fraction | None:
    """Identify a nearby rational rotation with a stable numerical return point."""
    if max_denominator < 1 or not isfinite(phase_tol) or phase_tol <= 0:
        raise ValueError("Use a positive denominator bound and phase tolerance")
    candidate = Fraction(result.rho).limit_denominator(max_denominator)

    def iterate(phi: float) -> float:
        for _ in range(candidate.denominator):
            phi = advance(phi)
        return phi

    displacement = candidate.numerator * tau
    phase = result.phase
    for _ in range(8):
        residual = iterate(phase) - phase - displacement
        delta = 1e-4
        multiplier = (iterate(phase + delta) - iterate(phase - delta)) / (2 * delta)
        if not 0 <= multiplier < 1 - 1e-5:
            return None
        if abs(residual) <= phase_tol:
            return candidate
        correction = residual / (1 - multiplier)
        if abs(correction) > tau / (2 * candidate.denominator):
            return None
        phase = (phase + correction) % tau
    return None
