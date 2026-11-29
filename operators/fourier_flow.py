from collections import Counter
from collections.abc import Callable
from cmath import exp
from math import isfinite, log, tau
from operator import index
from sys import float_info
from typing import Literal

import numpy as np

from models.biharmonic import biharmonic_rhs
from operators.integral_flow import IntegralFlow, velocity_extrema
from operators.laurent_mobius import MobiusLaurent
from operators.laurent_series import laurent_coefficient


DEFAULT_PHASE_TOLERANCE = 1e-12
DEFAULT_COEFFICIENT_TOLERANCE = 2e-13
DEFAULT_QUADRATURE_TOLERANCE = DEFAULT_COEFFICIENT_TOLERANCE
_HORNER_MAX_ORDER = 32
CoefficientMethod = Literal["quadrature", "laurent", "laurent-mobius"]
COEFFICIENT_METHODS = ("quadrature", "laurent", "laurent-mobius")


class FourierFlow:
    """Lifted biharmonic flow with a truncated Fourier series for the inverse.

    By default, select the first monotone truncation meeting the sampled
    inverse tolerance. A fixed order always reports its sampled error and
    requires it to meet the tolerance when one is supplied.
    The Laurent method uses binomial series for the coefficients.
    For biharmonic drift, laurent-mobius first changes the circle coordinate
    to remove the dominant pole's integer power before expanding the series.
    coefficient_tolerance overrides the legacy quadrature_tolerance argument.
    With allow_integral_fallback=False an unavailable Fourier flow raises
    RuntimeError before any IntegralFlow can be constructed.
    """

    def __init__(
        self, a: float, b: float, c: float = 0.0, order: int | None = None, *,
        phase_tolerance: float | None = None,
        quadrature_tolerance: float = DEFAULT_QUADRATURE_TOLERANCE,
        max_order: int = 128,
        coefficient_method: CoefficientMethod = "quadrature",
        coefficient_tolerance: float | None = None,
        allow_integral_fallback: bool = True,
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
        if coefficient_method not in COEFFICIENT_METHODS:
            raise ValueError(f"Use one of {COEFFICIENT_METHODS} as the coefficient method")
        if coefficient_tolerance is None:
            coefficient_tolerance = quadrature_tolerance
        if not isfinite(coefficient_tolerance) or coefficient_tolerance <= 0:
            raise ValueError("Use a positive finite coefficient tolerance")
        if not all(map(isfinite, (a, b, c))):
            raise ValueError("Flow coefficients must be finite")

        self.fallback_reason: str | None = None
        self.selected_order: int | None = None
        self.inverse_error: float | None = None
        self.checked_order: int | None = None
        self._integral: IntegralFlow | None = None
        self._mobius: MobiusLaurent | None = None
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
            if coefficient_method == "laurent-mobius" and cc != 0:
                try:
                    self._mobius = MobiusLaurent(aa, bb, cc, self._poles)
                except (ArithmeticError, ValueError):
                    self.fallback_reason = "ill-conditioned Mobius transform"
                else:
                    self._poles = np.array([complex(*root) for root in self._mobius.poles])
                    self._weights = np.array([complex(*weight) for weight in self._mobius.weights])
                    self._mean = float(self._mobius.mean)
                    self._slope = float(self._mobius.slope)
            if self.fallback_reason is None:
                self.fallback_reason = self._prepare_inverse(
                    order, max_order, phase_tolerance, coefficient_tolerance, coefficient_method,
                )

        if self.fallback_reason:
            if not allow_integral_fallback:
                raise RuntimeError(
                    f"Fourier half-flow unavailable for (a, b, c)=({a:g}, {b:g}, {c:g}) rad/s: "
                    f"{self.fallback_reason}"
                )
            self._integral = IntegralFlow(a, b, c)

    def _prepare_primitive(self, a: float, b: float, c: float) -> bool:
        # With z = exp(i phi), dH = z dz / (i P(z)), where P(z) = z**2 f(phi).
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
        if np.count_nonzero(inside) * 2 != len(roots):
            return False
        poles = roots[inside]
        if np.any(np.abs(poles) >= 1 - 16 * float_info.epsilon):
            return False

        derivative = np.polyval(np.polyder(polynomial), poles)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            residues = (1 if c == 0 else poles) / (1j * derivative)
            slope = float(np.real(1j * np.sum(residues)))
            phases = tau * np.arange(32) / 32
            z = np.exp(1j * phases)
            velocity = a - b * np.sin(phases) - c * np.sin(2 * phases)
            # Outer roots are reciprocal conjugates of the inner roots, with
            # conjugate weights in the periodic logarithms. Validate the
            # resulting derivative, including near repeated roots.
            reconstructed = slope + 2 * np.real(
                np.sum(1j * residues * poles / (z[:, None] - poles), axis=1)
            )
        if not np.all(np.abs(reconstructed * velocity - 1) < 2e-10):
            return False

        # For an inner root, log(z-r) = i phi + log(1-r/z) on the lift.
        # All remaining log arguments stay in the right half-plane.
        if not isfinite(slope) or slope * a <= 0:
            return False

        self._slope = slope
        self._poles = poles
        self._weights = residues / self._slope
        # Each periodic logarithm has zero mean. Its integration constant gives
        # the mean of H^-1(t) - 2 pi t / T by integration by parts.
        self._mean = float(2 * np.real(self._weights @ np.log1p(-poles)))
        return True

    def _coordinate(self, phi: float | np.ndarray) -> float | np.ndarray:
        """Return 2 pi H(phi) / T, with T signed for negative drift."""
        z = np.exp(-1j * np.asarray(phi)[..., None])
        periodic = 2 * np.real(np.log1p(-z * self._poles) @ self._weights)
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

    def _laurent(self, order: int, tolerance: float) -> np.ndarray:
        # Conjugation exchanges z and 1/z on the unit circle.
        poles = np.concatenate((self._poles, self._poles.conj()))
        directions = np.repeat((-1, 1), len(self._poles))
        weights = np.concatenate((self._weights, self._weights.conj()))
        coefficients = []
        error = 0.0
        for n in range(1, order + 1):
            result = laurent_coefficient(
                n, poles, directions, -1j * n * weights, tolerance * n / (4 * order),
            )
            if result is None:
                break
            coefficient, uncertainty = result
            error += 2 * uncertainty / n
            if not isfinite(error) or error > tolerance:
                break
            coefficients.append(exp(1j * n * self._mean) * coefficient / (1j * n))
        return np.array(coefficients, dtype=complex)

    @staticmethod
    def _is_monotone(coefficients: np.ndarray) -> bool:
        order = len(coefficients)
        harmonics = np.arange(1, order + 1)
        derivative = 1j * harmonics * coefficients
        if 2 * np.sum(np.abs(derivative)) >= 1:
            # Bound the error of linear interpolation of the slope between
            # samples by h**2/8 times its maximum second derivative.
            curvature = 2 * np.sum(harmonics**2 * np.abs(derivative))
            count = max(128, 16 * order)
            for _ in range(5):
                samples = np.zeros(count, dtype=complex)
                samples[1:order + 1] = derivative
                slopes = 1 + 2 * np.fft.ifft(samples, norm="forward").real
                minimum = np.min(slopes)
                if minimum <= 0:
                    return False
                if minimum > (tau / count)**2 * curvature / 8:
                    return True
                count *= 2
            return False
        return True

    def _prepare_inverse(
        self, order: int | None, max_order: int,
        phase_tolerance: float | None, coefficient_tolerance: float,
        coefficient_method: CoefficientMethod,
    ) -> str | None:
        limit = max_order if order is None else order
        block = min(16, limit) if order is None else order
        # Check a full turn on a shifted phase grid to estimate the inverse
        # error over all target coordinates.
        count = max(1024, 16 * limit)
        phase = tau * (np.arange(count) + 0.5) / count
        coordinate = self._coordinate(phase)
        exponent = np.exp(1j * coordinate)
        start = 1 if order is None else order
        while True:
            if self._mobius is not None:
                # Summing 1/n through limit costs at most 1+log(limit).
                budget = coefficient_tolerance / (4 * (1 + log(limit)))
                coefficients = self._mobius.spectrum(block, budget)
            elif coefficient_method != "quadrature":
                coefficients = self._laurent(block, coefficient_tolerance)
            else:
                coefficients = self._quadrature(block, coefficient_tolerance)
                if coefficients is None:
                    if block == limit:
                        return "quadrature did not converge"
                    # The larger block starts quadrature on a finer phase grid.
                    block = min(2 * block, limit)
                    continue
            # Keep the last computed spectrum available even on fallback.
            self.inverse_coefficients = (complex(self._mean), *map(complex, coefficients))
            if len(coefficients) < block and order is not None:
                return "Laurent coefficient tolerance not met"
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
            if len(coefficients) < block:
                return "Laurent coefficient tolerance not met"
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

    def step_with_derivative(self, phi: float, duration: float) -> tuple[float, float]:
        """Return the lifted Fourier step and its derivative in the input phase."""
        if self._integral is not None and duration != 0:
            raise RuntimeError("The analytic Fourier derivative requires a Fourier step")
        result = self.step(phi, duration)
        if duration == 0 or self._constant:
            return result, 1.0

        phase = phi % tau
        travel = (duration * self._scale / self._slope) % tau
        target = (self._coordinate(phase) + travel) % tau
        z = exp(1j * phase)
        coordinate_slope = 1 + 2 * np.real(
            np.sum(1j * self._weights * self._poles / (z - self._poles))
        )
        unit = exp(1j * target)
        inverse_derivative = 0j
        for harmonic in range(len(self.inverse_coefficients) - 1, 0, -1):
            inverse_derivative = inverse_derivative * unit + harmonic * self.inverse_coefficients[harmonic]
        inverse_slope = 1 + 2 * (1j * unit * inverse_derivative).real
        return result, float(coordinate_slope * inverse_slope)


def square_wave_map(
    drifts: tuple[float, float], b: float, c: float, period: float, order: int | None = None, *,
    phase_tolerance: float | None = None,
    quadrature_tolerance: float = DEFAULT_QUADRATURE_TOLERANCE,
    max_order: int = 128,
    fallback_counts: Counter[str] | None = None,
    coefficient_method: CoefficientMethod = "quadrature",
    coefficient_tolerance: float | None = None,
    allow_integral_fallback: bool = True,
) -> Callable[[float], float]:
    """Build the lifted Poincare map, applying the positive drive half first."""
    if not isfinite(period) or period <= 0:
        raise ValueError("The drive period must be positive and finite")
    first, second = (
        FourierFlow(
            a, b, c, order, phase_tolerance=phase_tolerance,
            quadrature_tolerance=quadrature_tolerance, max_order=max_order,
            coefficient_method=coefficient_method, coefficient_tolerance=coefficient_tolerance,
            allow_integral_fallback=allow_integral_fallback,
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
