from bisect import bisect_right
from collections.abc import Callable
from math import acos, copysign, cos, exp, fsum, hypot, isfinite, log, log1p, sin, tau
from sys import float_info

from scipy.integrate import quad
from scipy.optimize import brentq

from models.biharmonic import biharmonic_rhs


_PHASE_TOL = 2e-13


class IntegralFlow:
    """Autonomous flow of a - b sin(phi) - c sin(2 phi) on the lifted circle."""

    def __init__(self, a: float, b: float, c: float = 0.0) -> None:
        if not all(map(isfinite, (a, b, c))):
            raise ValueError("Flow coefficients must be finite")
        self._scale = max(abs(a), abs(b), abs(c))
        self._constant = b == c == 0
        if self._constant:
            self._a = a
            self.equilibria = ()
            return

        self._a, self._b, self._c = (
            coefficient / self._scale for coefficient in (a, b, c)
        )
        extrema = self._extrema()
        self.equilibria = self._find_equilibria(extrema)
        if not self.equilibria:
            self._speed_bound = abs(self._a) + abs(self._b) + abs(self._c)
            self._slow_points = tuple(
                (phase, self._velocity_change(phase),
                 fsum((a, -b * sin(phase), -c * sin(2 * phase))) / self._scale)
                for phase in extrema if abs(self._velocity(phase)) < 0.05
            )
            self._turn_time = self._travel_time(0.0, 1.0, tau)

    def _velocity(self, phi: float) -> float:
        return biharmonic_rhs(phi, self._a, self._b, self._c)

    def _extrema(self) -> tuple[float, ...]:
        # The only possible tangencies occur at 4c cos²(phi) + b cos(phi) - 2c = 0.
        if self._c == 0:
            cosines = (0.0,)
        else:
            discriminant = hypot(self._b, self._c * (32 ** 0.5))
            numerator = -0.5 * (self._b + copysign(discriminant, self._b))
            cosines = (numerator / (4 * self._c), -2 * self._c / numerator)

        phases = set()
        for cosine in cosines:
            if -1 < cosine < 1:
                phase = acos(cosine)
                phases.update((phase, tau - phase))
        return tuple(sorted(phases))

    def _find_equilibria(self, extrema: tuple[float, ...]) -> tuple[float, ...]:
        phases = (0.0, *extrema, tau)
        values = [self._velocity(phase) if phase != tau else self._a for phase in phases]
        zero_tol = 4 * float_info.epsilon * max(abs(self._a), abs(self._b), abs(self._c))
        values = [0.0 if abs(value) <= zero_tol else value for value in values]

        roots = {phase for phase, value in zip(phases[:-1], values[:-1]) if value == 0}
        for left, right, f_left, f_right in zip(phases, phases[1:], values, values[1:]):
            if f_left * f_right < 0:
                roots.add(brentq(self._velocity, left, right, xtol=_PHASE_TOL / 10))
        return tuple(sorted(roots))

    def _velocity_change(self, center: float) -> Callable[[float], float]:
        b_sin = self._b * sin(center)
        c_sin = self._c * sin(2 * center)
        c_cos = self._c * cos(2 * center)
        slope = -self._b * cos(center) - 2 * c_cos

        def change(offset: float) -> float:
            # Compute f(center + offset) - f(center) without cancelling close values.
            one_minus_cos = 2 * sin(offset / 2) ** 2
            sine = sin(offset)
            return (slope + 2 * c_cos * one_minus_cos) * sine + (
                b_sin * one_minus_cos + 2 * c_sin * sine ** 2
            )

        return change

    def _travel_time(self, phase: float, direction: float, distance: float) -> float:
        def reciprocal_velocity(traveled: float) -> float:
            point = phase + direction * traveled
            for center, change, velocity in self._slow_points:
                offset = (point - center + tau / 2) % tau - tau / 2
                if abs(offset) < 0.25:
                    return 1 / abs(velocity + change(offset))
            return 1 / abs(self._velocity(point))

        breakpoints = [(direction * (center - phase)) % tau for center, _, _ in self._slow_points]
        return quad(reciprocal_velocity, 0, distance,
                    points=[point for point in breakpoints if 0 < point < distance],
                    epsabs=2e-12, epsrel=2e-12)[0]

    def _running_step(self, phase: float, time: float) -> float:
        direction = copysign(1, self._a * time)
        turns, target = divmod(abs(time), self._turn_time)
        if target > self._turn_time / 2:
            turns += 1
            target -= self._turn_time
        if target == 0:
            return phase + direction * turns * tau
        partial_direction = direction if target > 0 else -direction
        target = abs(target)
        upper = min(tau, self._speed_bound * target * 1.01)
        distance = brentq(
            lambda distance: self._travel_time(phase, partial_direction, distance) - target,
            0, upper, xtol=_PHASE_TOL,
        )
        return phase + direction * turns * tau + partial_direction * distance

    def _bounded_step(self, phase: float, time: float) -> float:
        roots = self.equilibria
        index = bisect_right(roots, phase)
        left = roots[index - 1] if index else roots[-1] - tau
        right = roots[index] if index < len(roots) else roots[0] + tau
        if phase == left or phase == right:
            return phase

        direction = copysign(1, self._velocity((left + right) / 2) * time)
        endpoint = right if direction > 0 else left
        other = left if direction > 0 else right
        distance = abs(endpoint - phase)
        if distance <= _PHASE_TOL:
            return endpoint

        at_endpoint = self._velocity_change(endpoint)
        at_other = self._velocity_change(other)
        width = right - left

        # The log ratio of distances to the roots maps the interval onto R
        # and keeps the reciprocal-velocity integral regular near simple roots.
        start = log(abs(phase - other)) - log(distance)
        limit = log(width / _PHASE_TOL) - start

        def nearest_distance(coordinate: float) -> float:
            ratio = exp(-abs(coordinate))
            return width * ratio / (1 + ratio)

        def integrand(coordinate: float) -> float:
            nearest = nearest_distance(coordinate)
            if coordinate >= 0:
                velocity = at_endpoint(-direction * nearest)
            else:
                velocity = at_other(direction * nearest)
            return nearest * (1 - nearest / width) / abs(velocity)

        def time_at(offset: float) -> float:
            return quad(integrand, start, start + offset, epsabs=2e-11, epsrel=2e-10)[0]

        target = abs(time)
        upper = min(log1p(target / width) + 1, limit)
        while time_at(upper) < target:
            if upper == limit:
                return endpoint
            upper = min(2 * upper, limit)
        end = start + brentq(lambda s: time_at(s) - target, 0, upper, xtol=_PHASE_TOL)
        nearest = nearest_distance(end)
        if end >= 0:
            return endpoint - direction * nearest
        return other + direction * nearest

    def step(self, phi: float, duration: float) -> float:
        """Advance by a signed duration, retaining every complete turn."""
        if not isfinite(phi) or not isfinite(duration):
            raise ValueError("Phase and duration must be finite")
        if duration == 0:
            return phi
        if self._constant:
            return phi + self._a * duration
        turns, phase = divmod(phi, tau)
        time = self._scale * duration
        if self.equilibria:
            end = self._bounded_step(phase, time)
        else:
            end = self._running_step(phase, time)
        return turns * tau + end


def square_wave_map(
    drifts: tuple[float, float], b: float, c: float, period: float,
) -> Callable[[float], float]:
    """Build the lifted Poincare map, applying the positive drive half first."""
    if not isfinite(period) or period <= 0:
        raise ValueError("The drive period must be positive and finite")
    first, second = (IntegralFlow(a, b, c) for a in drifts)
    half_period = period / 2

    def advance(phi: float) -> float:
        return second.step(first.step(phi, half_period), half_period)

    return advance
