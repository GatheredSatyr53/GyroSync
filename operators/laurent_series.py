from functools import reduce
from sys import float_info

import numpy as np


_MAX_DEGREE = 2048


def laurent_coefficient(
    harmonic: int, poles: np.ndarray, directions: np.ndarray, powers: np.ndarray,
    tolerance: float,
) -> tuple[complex, float] | None:
    """Extract [z**harmonic] of the product of (1 - p*z**d)**power.

    Return the coefficient and an absolute error estimate (truncation and
    floating point). The estimate treats the supplied poles and powers as fixed.
    """
    magnitude = np.abs(poles)
    degree = 8
    while degree <= _MAX_DEGREE:
        k = np.arange(1, degree + 1)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            ratios = poles[:, None] * ((k - 1 - powers[:, None]) / k)
            terms = np.column_stack((np.ones(len(poles)), np.cumprod(ratios, axis=1)))
            absolute = np.abs(terms)

            # As k increases, 1/k approaches zero. Convexity of the modulus
            # bounds all subsequent ratios by the larger endpoint modulus.
            next_ratio = np.abs(poles * ((degree - powers) / (degree + 1)))
            tail_ratio = np.maximum(magnitude, next_ratio)
            if np.all(tail_ratio < 1):
                norms = np.sum(absolute, axis=1)
                tails = absolute[:, -1] * next_ratio / (1 - tail_ratio)
                # Expand the difference of products without subtracting
                # nearly equal products of norms.
                tail_error = sum(
                    tails[j] * np.prod(norms[:j]) * np.prod(norms[j + 1:] + tails[j + 1:])
                    for j in range(len(poles))
                )
                if tail_error <= tolerance:
                    break
        degree *= 2
    else:
        return None

    negative = directions < 0
    positive_series = reduce(np.convolve, terms[~negative])
    negative_series = reduce(np.convolve, terms[negative])
    count = min(len(positive_series) - harmonic, len(negative_series))
    if count <= 0:
        return 0j, float(tail_error)

    # The exponent difference is n exactly when the degrees are n+j and j.
    coefficient = np.dot(positive_series[harmonic:harmonic + count], negative_series[:count])
    positive_norm = reduce(np.convolve, absolute[~negative])[harmonic:harmonic + count]
    negative_norm = reduce(np.convolve, absolute[negative])[:count]
    # A product contributing to this dot product uses n+2j recurrence steps.
    # Weight its absolute size to detect loss of accuracy by cancellation.
    work = harmonic + 2 * np.arange(count) + len(poles)
    roundoff = 16 * float_info.epsilon * np.dot(positive_norm * negative_norm, work)
    return complex(coefficient), float(tail_error + roundoff)
