"""Laurent extraction after removing the dominant Blaschke factor."""

from cmath import exp, phase
from decimal import Decimal, localcontext
from math import fsum, isfinite
from sys import float_info

import numpy as np
from scipy.signal import lfilter


_PRECISION = 48
_MAX_CUTOFF = 16384


def decimal_pair(value: complex) -> tuple[Decimal, Decimal]:
    return Decimal(float(value.real)), Decimal(float(value.imag))


def multiply(u, v):
    a, b = u
    c, d = v
    return a * c - b * d, a * d + b * c


def divide(u, v):
    c, d = v
    scale = c * c + d * d
    real, imag = multiply(u, (c, -d))
    return real / scale, imag / scale


def refined_primitive(a: float, b: float, c: float, guesses: np.ndarray, digits: int):
    """Refine the two inner roots of the normalized biharmonic polynomial."""
    aa, bb, cc = map(Decimal, (a, b, c))
    polynomial = ((0, cc / 2), (0, bb / 2), (aa, 0), (0, -bb / 2), (0, -cc / 2))
    poles = []
    residues = []
    root_tolerance = Decimal(10) ** (-(digits // 2))
    for guess in guesses:
        root = decimal_pair(guess)
        for _ in range(8):
            value = polynomial[0]
            derivative = (0, 0)
            for term in polynomial[1:]:
                dr, di = multiply(derivative, root)
                derivative = dr + value[0], di + value[1]
                vr, vi = multiply(value, root)
                value = vr + term[0], vi + term[1]
            rr, ri = divide(value, derivative)
            updated = root[0] - rr, root[1] - ri
            if updated == root:
                break
            root = updated
        if max(abs(rr), abs(ri)) > root_tolerance or root[0]**2 + root[1]**2 >= 1:
            raise ValueError("Inner root refinement did not converge")
        poles.append(root)
        residues.append(divide(root, (-derivative[1], derivative[0])))
    slope = -sum(imag for _, imag in residues)
    weights = [(real / slope, imag / slope) for real, imag in residues]
    mean = Decimal(0)
    tolerance = Decimal(10) ** (-digits - 4)
    for root, weight in zip(poles, weights):
        power = root
        for k in range(1, 8 * _MAX_CUTOFF):
            if max(map(abs, power)) <= tolerance:
                break
            mean -= 2 * multiply(weight, power)[0] / k
            power = multiply(power, root)
        else:
            raise ArithmeticError("Primitive logarithm series did not converge")
    return poles, weights, mean, slope


def _tail(a: float, b: float, t_plus: float, t_minus: float, ratio: float) -> float:
    """Sum (a + j*t_plus) (b + j*t_minus) ratio**j for j >= 1."""
    if ratio >= 1:
        return float("inf")
    gap = 1 - ratio
    return ratio / gap * (
        a * b + (a * t_minus + b * t_plus) / gap
        + t_plus * t_minus * (1 + ratio) / gap**2
    )


def _double_group(p, q, power, degree):
    k = np.arange(1, degree + 1)
    with np.errstate(under="ignore"):
        terms = np.r_[1, np.cumprod(p * (k - 1 - power) / k)]
    series = lfilter([1], [1, -q], terms)
    norm = np.abs(terms)
    # The geometric recurrence propagates local rounding errors with |q|.
    previous = np.r_[0, abs(q) * np.abs(series[:-1])]
    error = 16 * float_info.epsilon * lfilter(
        [1], [1, -abs(q)], np.arange(1, degree + 2) * norm + previous,
    )
    return series, error, norm[-1] * (1 + 16 * float_info.epsilon * (degree + 1))


def _decimal_product(n, cutoff, p, q, weight):
    """Compute the same grouped sums at higher precision when needed."""
    pr, pi = p
    qr, qi = q
    wr, wi = weight
    with localcontext(prec=_PRECISION):
        positive = (Decimal(1), Decimal(0))
        negative = positive
        plus_term = positive
        minus_term = negative
        total_r = total_i = Decimal(0)
        mass = Decimal(0)
        # Majorize rounding in the binomial recurrence, then propagate it
        # through the geometric recurrence and into the diagonal product.
        unit = Decimal(16).scaleb(1 - _PRECISION)
        abs_q = (qr * qr + qi * qi).sqrt()
        plus_error = minus_error = error = Decimal(0)
        h = n * wr
        for k in range(1, n + cutoff + 1):
            g = k - 1 + n * wi
            plus_term = multiply(plus_term, ((pr * g + pi * h) / k, (pr * h - pi * g) / k))
            mr, mi = multiply((qr, -qi), positive)
            plus_error = abs_q * plus_error + unit * (
                (k + 1) * (abs(plus_term[0]) + abs(plus_term[1])) + abs(mr) + abs(mi)
            )
            positive = mr + plus_term[0], mi + plus_term[1]
            j = k - n
            if j < 0:
                continue
            if j > 0:
                g = j - 1 - n * wi
                minus_term = multiply(minus_term, ((pr * g - pi * h) / j, (pr * h + pi * g) / j))
                mr, mi = multiply((qr, qi), negative)
                minus_error = abs_q * minus_error + unit * (
                    (j + 1) * (abs(minus_term[0]) + abs(minus_term[1])) + abs(mr) + abs(mi)
                )
                negative = mr + minus_term[0], mi + minus_term[1]
            dr, di = multiply(positive, negative)
            total_r += dr
            total_i += di
            a = abs(positive[0]) + abs(positive[1])
            b = abs(negative[0]) + abs(negative[1])
            mass += a * b
            # Accumulate error from computed terms independently of their signs.
            error += plus_error * b + minus_error * (a + plus_error)
        error += unit * (cutoff + 1) * mass
        return (
            complex(float(total_r), float(total_i)), float(error),
            float(a + plus_error), float(b + minus_error),
            float(abs(plus_term[0]) + abs(plus_term[1])),
            float(abs(minus_term[0]) + abs(minus_term[1])),
        )


class MobiusLaurent:
    """The transformed integrand has two binomial and two geometric factors."""

    def __init__(self, a: float, b: float, c: float, guesses: np.ndarray):
        with localcontext(prec=_PRECISION):
            self.poles, self.weights, self.mean, self.slope = refined_primitive(
                a, b, c, guesses, _PRECISION,
            )
            i = max(range(2), key=lambda j: abs(guesses[j]))
            r, s = self.poles[i], self.poles[1 - i]
            self.weight = self.weights[1 - i]
            tr, ti = multiply(s, (r[0], -r[1]))
            # w=(z-r)/(1-conj(r)*z) absorbs the integer powers of the
            # dominant pole. The secondary pole maps to p, while the
            # Jacobian contributes geometric factors at q=-r and conj(q).
            self.p = divide((s[0] - r[0], s[1] - r[1]), (1 - tr, -ti))
            self.q = -r[0], -r[1]
            self.jacobian = float(1 - r[0]**2 - r[1]**2)
        self._p = complex(*self.p)
        self._q = complex(*self.q)
        self._weight = complex(*self.weight)
        if not (abs(self._p) < 1 and abs(self._q) < 1 and self.jacobian > 0):
            raise ValueError("Transformed poles must be inside the unit circle")
        origin = (1 + self._q) / (1 + self._q.conjugate())
        self._offset = phase(origin) + 2 * (self._weight * np.log1p(-self._p / origin)).real
        self.max_cutoff = 0
        self.max_degree = 0
        self.decimal_count = 0
        self.coefficients: list[complex] = []
        self.float_coefficients: list[complex] = []

    def spectrum(self, order: int, tolerance: float) -> np.ndarray:
        for n in range(len(self.coefficients) + 1, order + 1):
            coefficient = self._coefficient(n, tolerance)
            if coefficient is None:
                break
            self.coefficients.append(coefficient)
        return np.array(self.coefficients[:order], dtype=complex)

    def _coefficient(self, n: int, tolerance: float) -> complex | None:
        p, q = self._p, self._q
        gm = -1j * n * self._weight
        gp = -gm.conjugate()
        # On either side A_k obeys A_k = q A_(k-1) + t_k. For future
        # steps, t_k contracts by at most the largest endpoint ratio.
        cutoff = 16
        while cutoff <= _MAX_CUTOFF:
            degree = cutoff + n
            r_plus = max(abs(q), abs(p), abs(p * ((degree - gp) / (degree + 1))))
            r_minus = max(abs(q), abs(p), abs(p * ((cutoff - gm) / (cutoff + 1))))
            a, ea, ta = _double_group(p.conjugate(), q.conjugate(), gp, degree)
            b, eb, tb = _double_group(p, q, gm, cutoff)
            a, ea = a[n:], ea[n:]
            am, bm = np.abs(a), np.abs(b)
            # For j >= 1 the omitted term on each diagonal side is bounded
            # by r**j * (|A_K| + j*|t_K|). Multiply the two envelopes.
            tail = _tail(am[-1] + ea[-1], bm[-1] + eb[-1], ta, tb, r_plus * r_minus)
            if tail * self.jacobian > tolerance / 2 and cutoff < _MAX_CUTOFF:
                cutoff *= 2
                continue
            error = np.sum(ea * bm + eb * (am + ea) + 8 * float_info.epsilon * am * bm)
            products = a * b
            float_value = complex(float("nan"))
            if np.all(np.isfinite(products)):
                float_value = complex(fsum(products.real), fsum(products.imag))
            if (tail + error) * self.jacobian <= tolerance:
                value = float_value
                break
            value, error, am, bm, ta, tb = _decimal_product(n, cutoff, self.p, self.q, self.weight)
            tail = _tail(am, bm, ta, tb, r_plus * r_minus)
            if (tail + error) * self.jacobian <= tolerance:
                self.decimal_count += 1
                break
            cutoff *= 2
        else:
            return None
        factor = self.jacobian * exp(1j * n * self._offset) / (1j * n)
        coefficient = factor * value
        if not isfinite(abs(coefficient)):
            return None
        self.max_cutoff = max(self.max_cutoff, cutoff)
        self.max_degree = max(self.max_degree, n + cutoff)
        self.float_coefficients.append(factor * float_value)
        return coefficient
