from collections.abc import Callable
from fractions import Fraction
from functools import lru_cache
from math import tau

import numpy as np
from scipy.optimize import brentq, minimize_scalar


def return_extrema(
    advance: Callable[[float], float], lock: Fraction, samples: int,
) -> tuple[float, float]:
    """Find extrema of the lifted q-return displacement relative to p turns."""
    def residual(phase: float) -> float:
        end = phase
        for _ in range(lock.denominator):
            end = advance(end)
        return end - phase - lock.numerator * tau

    spacing = tau / samples
    values = np.array([residual(i * spacing) for i in range(samples)])
    extrema = []
    for sign in (1, -1):
        objective = sign * values
        best = min(objective)
        if np.ptp(objective) > 1e-12:
            for i in range(samples):
                left, middle, right = objective[i - 1], objective[i], objective[(i + 1) % samples]
                if middle <= min(left, right) and middle < max(left, right):
                    result = minimize_scalar(
                        lambda phase: sign * residual(phase),
                        bounds=((i - 1) * spacing, (i + 1) * spacing),
                        method="bounded", options={"xatol": 1e-9},
                    )
                    best = min(best, result.fun)
        extrema.append(sign * best)
    return tuple(extrema)


def locking_edges(
    make_map: Callable[[float], Callable[[float], float]],
    lock: Fraction, period: float, span: float, samples: int, tolerance: float,
) -> tuple[float | None, float | None]:
    center = float(lock) / period
    left, right = center - span, center + span

    @lru_cache(maxsize=None)
    def extrema(detuning: float) -> tuple[float, float]:
        return return_extrema(make_map(detuning), lock, samples)

    edges = []
    for i in (1, 0):
        lower, upper = extrema(left)[i], extrema(right)[i]
        if lower <= 0 <= upper:
            edges.append(brentq(lambda detuning: extrema(detuning)[i], left, right, xtol=tolerance))
        else:
            edges.append(None)
    return tuple(edges)
