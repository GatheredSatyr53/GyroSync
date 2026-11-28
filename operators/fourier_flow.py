from collections import Counter
from collections.abc import Callable
from cmath import exp
from math import isfinite, tau
from operator import index
from sys import float_info

import numpy as np

from models.biharmonic import biharmonic_rhs
from operators.integral_flow import IntegralFlow, velocity_extrema


DEFAULT_PHASE_TOLERANCE = 1e-12
DEFAULT_QUADRATURE_TOLERANCE = 2e-13
_HORNER_MAX_ORDER = 32


class FourierFlow:
    """Lifted biharmonic flow with a truncated Fourier series for the inverse.

    By default, select the first monotone truncation meeting the sampled
    inverse tolerance. A fixed order always reports its sampled error and
    requires it to meet the tolerance when one is supplied.
    """

    def __init__(
        self, a: float, b: float, c: float = 0.0, order: int | None = None, *,
        phase_tolerance: float | None = None,
        quadrature_tolerance: float = DEFAULT_QUADRATURE_TOLERANCE,
        max_order: int = 128,
    ) -> None:
        if order is not None:
            order = index(order)
        max_order = index(max_order)
        if max_order < 1 or (order is not None and order < 1):
            raise ValueError("Use positive Fourier orders")
        if order is None and phase_tolerance is None:
            phase_tolerance = DEFAULT_PHASE_TOLERANCE
        if phase_tolerance is not None and (not isfinite(phase_tolerance) or phase_tolerance <= 0):
            raise ValueError("Use a positive finite phase tolerance")
        if not isfinite(quadrature_tolerance) or quadrature_tolerance <= 0:
            raise ValueError("Use a positive finite quadrature tolerance")
        if not all(map(isfinite, (a, b, c))):
            raise ValueError("Flow coefficients must be finite")

        self.fallback_reason: str | None = None
        self.selected_order: int | None = None
        self.inverse_error: float | None = None
        self.checked_order: int | None = None
        self._integral: IntegralFlow | None = None
        self._reversed_coefficients: tuple[complex, ...] = ()
        self.inverse_coefficients: tuple[complex, ...] = ()
        self._constant = b == c == 0
        self._a = a
        if self._constant:
            self.inverse_coefficients = (0j,)
            self.selected_order = self.checked_order = 0
            self.inverse_error = 0.0
            return

        self._scale = max(abs(a), abs(b), abs(c))
        aa, bb, cc = (value / self._scale for value in (a, b, c))
        extrema = (0.0, *velocity_extrema(bb, cc))
        direction = 1 if aa > 0 else -1
        speeds = [direction * biharmonic_rhs(phi, aa, bb, cc) for phi in extrema]
        if min(speeds) <= 4 * float_info.epsilon:
            self.fallback_reason = "equilibria"
        elif not self._prepare_primitive(aa, bb, cc):
            self.fallback_reason = "ill-conditioned primitive"
        else:
            self.fallback_reason = self._prepare_inverse(
                order, max_order, phase_tolerance, quadrature_tolerance,
            )

        if self.fallback_reason:
            self._integral = IntegralFlow(a, b, c)

    def _prepare_primitive(self, a: float, b: float, c: float) -> bool:
        # With z = exp(i phi), dH = z dz / (i P(z)), where P(z) = z² f(phi).
        # When c = 0, cancel z before computing roots and residues.
        if c == 0:
            polynomial = np.array([0.5j * b, a, -0.5j * b])
        else:
            polynomial = np.array([0.5j * c, 0.5j * b, a, -0.5j * b, -0.5j * c])
        try:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                roots = np.roots(polynomial)
        except np.linalg.LinAlgError:
            return False
        inside = np.abs(roots) < 1
        poles = roots.copy()
        poles[~inside] = 1 / roots[~inside]
        if np.any(np.abs(poles) >= 1 - 16 * float_info.epsilon):
            return False

        derivative = np.polyval(np.polyder(polynomial), roots)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            residues = (1 if c == 0 else roots) / (1j * derivative)
            # Validate the partial fractions before using them, including near
            # repeated roots where the simple-pole representation is unstable.
            phases = tau * np.arange(32) / 32
            z = np.exp(1j * phases)
            velocity = a - b * np.sin(phases) - c * np.sin(2 * phases)
            reconstructed = (1j * z) * np.sum(residues / (z[:, None] - roots), axis=1)
        if not np.all(np.abs(reconstructed * velocity - 1) < 2e-10):
            return False

        # For an inner root, log(z-r) = i phi + log(1-r/z) on the lift.
        # All remaining log arguments stay in the right half-plane.
        self._slope = float(np.real(1j * np.sum(residues[inside])))
        if not isfinite(self._slope) or self._slope * a <= 0:
            return False

        self._poles = poles
        self._directions = np.where(inside, -1, 1)
        self._weights = residues / self._slope
        # Each periodic logarithm has zero mean. Its integration constant gives
        # the mean of H^-1(t) - 2 pi t / T by integration by parts.
        self._mean = float(np.real(self._weights @ np.log1p(-poles)))
        return True

    def _coordinate(self, phi: float | np.ndarray) -> float | np.ndarray:
        """Return 2 pi H(phi) / T, with T signed for negative drift."""
        z = np.exp(1j * np.asarray(phi)[..., None] * self._directions)
        periodic = np.real(np.log1p(-z * self._poles) @ self._weights)
        return phi + (periodic - self._mean)

    def _quadrature(self, order: int, tolerance: float) -> np.ndarray | None:
        # Periodic trapezoidal quadrature in phi, with no calls to H^-1.
        harmonics = np.arange(1, order + 1)
        count = max(64, 8 * order)
        previous = None
        for _ in range(7):
            phase = tau * np.arange(count) / count
            exponent = np.exp(-1j * self._coordinate(phase))
            power = exponent.copy()
            coefficients = np.empty(order, dtype=complex)
            for slot in range(order):
                coefficients[slot] = np.mean(power) / (1j * harmonics[slot])
                power *= exponent
            if previous is not None and 2 * np.sum(np.abs(coefficients - previous)) <= tolerance:
                return coefficients
            previous = coefficients
            count *= 2
        return None

    @staticmethod
    def _is_monotone(coefficients: np.ndarray) -> bool:
        order = len(coefficients)
        harmonics = np.arange(1, order + 1)
        derivative = 1j * harmonics * coefficients
        if 2 * np.sum(np.abs(derivative)) >= 1:
            # Certify a positive derivative between samples with a bound on
            # the magnitude of the second derivative of the truncated inverse.
            count = max(128, 16 * order)
            samples = np.zeros(count, dtype=complex)
            samples[1:order + 1] = derivative
            slopes = 1 + 2 * np.fft.ifft(samples, norm="forward").real
            margin = tau / count * np.sum(harmonics * np.abs(derivative))
            return bool(np.min(slopes) > margin)
        return True

    def _prepare_inverse(
        self, order: int | None, max_order: int,
        phase_tolerance: float | None, quadrature_tolerance: float,
    ) -> str | None:
        limit = max_order if order is None else order
        block = min(16, limit) if order is None else order
        # A shifted phase grid independent of the quadrature grid. Checking a
        # full turn estimates the inverse error over all target coordinates.
        count = max(1024, 16 * limit)
        phase = tau * (np.arange(count) + 0.5) / count
        coordinate = self._coordinate(phase)
        exponent = np.exp(1j * coordinate)
        start = 1 if order is None else order
        while True:
            coefficients = self._quadrature(block, quadrature_tolerance)
            if coefficients is None:
                if block == limit:
                    return "quadrature did not converge"
                # The larger block starts quadrature on a finer phase grid.
                block = min(2 * block, limit)
                continue
            # Keep the last computed spectrum available even on fallback.
            self.inverse_coefficients = (complex(self._mean), *map(complex, coefficients))
            residual = (coordinate - phase) + self._mean
            power = exponent.copy()
            reason = "inverse tolerance not met"
            for n, coefficient in enumerate(coefficients, start=1):
                residual += 2 * np.real(coefficient * power)
                power *= exponent
                if n < start:
                    continue
                self.checked_order = n
                self.inverse_error = float(np.max(np.abs(residual)))
                if phase_tolerance is not None and self.inverse_error > phase_tolerance:
                    continue
                if self._is_monotone(coefficients[:n]):
                    self.selected_order = n
                    self.inverse_coefficients = self.inverse_coefficients[:n + 1]
                    # For short series, one scalar exponential and Horner's
                    # recurrence are faster than allocating a NumPy vector.
                    if n <= _HORNER_MAX_ORDER:
                        self._reversed_coefficients = self.inverse_coefficients[:0:-1]
                    else:
                        self._coefficients = coefficients[:n]
                        self._harmonics = 1j * np.arange(1, n + 1)
                    return None
                reason = "monotonicity check failed"
            if block == limit:
                return reason
            start = block + 1
            block = min(2 * block, limit)

    def step(self, phi: float, duration: float) -> float:
        """Advance by a signed duration, retaining every complete turn."""
        if not isfinite(phi) or not isfinite(duration):
            raise ValueError("Phase and duration must be finite")
        if duration == 0:
            return phi
        if self._constant:
            return phi + self._a * duration
        if self._integral is not None:
            return self._integral.step(phi, duration)

        turns, phase = divmod(phi, tau)
        travel_turns, travel = divmod(duration * self._scale / self._slope, tau)
        extra_turns, target = divmod(self._coordinate(phase) + travel, tau)
        if self._reversed_coefficients:
            z = exp(1j * target)
            value = 0j
            for coefficient in self._reversed_coefficients:
                value = coefficient + z * value
            correction = (z * value).real
        else:
            correction = (self._coefficients @ np.exp(self._harmonics * target)).real
        return float((turns + travel_turns + extra_turns) * tau + target + (self._mean + 2 * correction))


def square_wave_map(
    drifts: tuple[float, float], b: float, c: float, period: float, order: int | None = None, *,
    phase_tolerance: float | None = None,
    quadrature_tolerance: float = DEFAULT_QUADRATURE_TOLERANCE,
    max_order: int = 128,
    fallback_counts: Counter[str] | None = None,
) -> Callable[[float], float]:
    """Build the lifted Poincare map, applying the positive drive half first."""
    if not isfinite(period) or period <= 0:
        raise ValueError("The drive period must be positive and finite")
    first, second = (
        FourierFlow(
            a, b, c, order, phase_tolerance=phase_tolerance,
            quadrature_tolerance=quadrature_tolerance, max_order=max_order,
        )
        for a in drifts
    )
    if fallback_counts is not None:
        fallback_counts.update(
            flow.fallback_reason for flow in (first, second) if flow.fallback_reason is not None
        )
    half_period = period / 2

    def advance(phi: float) -> float:
        return second.step(first.step(phi, half_period), half_period)

    return advance
