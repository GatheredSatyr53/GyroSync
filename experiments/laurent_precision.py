"""Compare Laurent spectra at several precisions just above the drift threshold."""

from cmath import exp
from decimal import Decimal, localcontext
from math import tau
from time import perf_counter

import numpy as np

from models.biharmonic import biharmonic_rhs
from operators.fourier_flow import FourierFlow
from operators.integral_flow import velocity_extrema
from operators.laurent_mobius import decimal_pair, multiply, refined_primitive


ORDER = 123
CUTOFFS = (256, 512, 1024, 2048)
DIGITS = (25, 39, 78)
ZERO = (Decimal(0), Decimal(0))
ONE = (Decimal(1), Decimal(0))


def unit_exponential(angle, digits):
    real, imag = ONE
    tr, ti = ONE
    k = 0
    tolerance = Decimal(10) ** (-digits - 4)
    while max(abs(tr), abs(ti)) > tolerance:
        k += 1
        tr, ti = -ti * angle / k, tr * angle / k
        real, imag = real + tr, imag + ti
    return real, imag


def product_series(poles, powers, degree):
    """Generate the same coefficients as a binomial convolution, in O(degree)."""
    (p, q), (g, h) = poles, powers
    # If F=(1-p*x)**g (1-q*x)**h, then
    # (1-(p+q)*x+p*q*x*x) F' = (-g*p-h*q+(g+h)*p*q*x) F.
    sr, si = p[0] + q[0], p[1] + q[1]
    pr, pi = multiply(p, q)
    gr, gi = multiply(g, p)
    hr, hi = multiply(h, q)
    ar, ai = -gr - hr, -gi - hi
    br, bi = multiply((g[0] + h[0], g[1] + h[1]), (pr, pi))
    # At degree k the second multiplier is B-(k-2)*p*q.
    br, bi = br + pr, bi + pi
    previous = (0, 0)
    current = (1, 0)
    terms = [current]
    for k in range(1, degree + 1):
        ur, ui = multiply((ar, ai), current)
        vr, vi = multiply((br, bi), previous)
        previous, current = current, ((ur + vr) / k, (ui + vi) / k)
        terms.append(current)
        ar, ai = ar + sr, ai + si
        br, bi = br - pr, bi - pi
    return terms


def recurrence_spectra(poles, weights, mean, base, cutoffs):
    spectra = {cutoff: [(mean, 0)] for cutoff in cutoffs}
    largest = max(cutoffs)
    phase = (1, 0)
    positive_poles = [(real, -imag) for real, imag in poles]
    for n in range(1, ORDER + 1):
        phase = multiply(phase, base)
        negative_powers = [(n * imag, -n * real) for real, imag in weights]
        positive_powers = [(-real, imag) for real, imag in negative_powers]
        positive = product_series(positive_poles, positive_powers, largest + n)
        negative = product_series(poles, negative_powers, largest)
        real, imag = 0, 0
        start = 0
        for cutoff in cutoffs:
            for j in range(start, cutoff + 1):
                cr, ci = multiply(positive[n + j], negative[j])
                real, imag = real + cr, imag + ci
            cr, ci = multiply(phase, (real, imag))
            spectra[cutoff].append((ci / n, -cr / n))
            start = cutoff + 1
    return spectra


def decimal_spectra(poles, weights, mean, digits, cutoffs):
    return recurrence_spectra(poles, weights, mean, unit_exponential(mean, digits), cutoffs)


def double_spectra(flow, cutoffs):
    """Use the same binomial recurrence and direct convolution as FourierFlow."""
    poles = np.r_[flow._poles, flow._poles.conj()]
    weights = np.r_[flow._weights, flow._weights.conj()]
    spectra = {cutoff: [complex(flow._mean)] for cutoff in cutoffs}
    k = np.arange(1, max(cutoffs) + ORDER + 1)
    for n in range(1, ORDER + 1):
        ratios = poles[:, None] * ((k - 1 + 1j * n * weights[:, None]) / k)
        terms = np.column_stack((np.ones(len(poles)), np.cumprod(ratios, axis=1)))
        positive = np.convolve(*terms[2:])
        negative = np.convolve(*terms[:2])
        for cutoff in cutoffs:
            coefficient = np.dot(positive[n:n + cutoff + 1], negative[:cutoff + 1])
            spectra[cutoff].append(exp(1j * n * flow._mean) * coefficient / (1j * n))
    return {cutoff: list(map(decimal_pair, spectrum)) for cutoff, spectrum in spectra.items()}


def discrepancy(left, right):
    differences = [
        ((Decimal(lr) - Decimal(rr)) ** 2 + (Decimal(li) - Decimal(ri)) ** 2).sqrt()
        for (lr, li), (rr, ri) in zip(left, right, strict=True)
    ]
    return max(differences[1:]), differences[0] + 2 * sum(differences[1:])


def inverse_error(flow, spectrum, primitive=None):
    coefficients = np.array([complex(float(real), float(imag)) for real, imag in spectrum])
    phases = tau * (np.arange(8192) + 0.5) / 8192
    if primitive is None:
        coordinate = flow._coordinate(phases)
    else:
        poles, weights, mean = primitive
        poles = np.array([complex(float(real), float(imag)) for real, imag in poles])
        weights = np.array([complex(float(real), float(imag)) for real, imag in weights])
        periodic = 2 * np.real(np.log1p(-np.exp(-1j * phases[:, None]) * poles) @ weights)
        coordinate = phases + (periodic - float(mean))
    modes = np.exp(1j * coordinate[:, None] * np.arange(1, ORDER + 1))
    residual = (coordinate - phases) + coefficients[0].real + 2 * (modes @ coefficients[1:]).real
    return np.max(np.abs(residual)), flow._is_monotone(coefficients[1:])


def main():
    b, c = 300.0, 100.0
    threshold = max(-biharmonic_rhs(phi, 0, b, c) for phi in velocity_extrema(b, c))
    a = 1.03 * threshold
    flow = FourierFlow(a, b, c, ORDER)
    quadrature = list(map(decimal_pair, flow.inverse_coefficients))
    cutoff = CUTOFFS[1]
    start = perf_counter()
    with np.errstate(under="ignore"):
        double = double_spectra(flow, CUTOFFS[1:])
    print(f"a = {a:.12f} Hz, b = {b:g} Hz, c = {c:g} Hz, N = {ORDER}", flush=True)
    print(f"float64 direct convolution: {perf_counter() - start:.2f} s", flush=True)
    factor = exp(1j * flow._mean)
    double_recurrence = recurrence_spectra(
        [(float(z.real), float(z.imag)) for z in flow._poles],
        [(float(z.real), float(z.imag)) for z in flow._weights],
        flow._mean, (factor.real, factor.imag), (cutoff,),
    )[cutoff]
    spectra = {}
    poles = list(map(decimal_pair, flow._poles))
    weights = list(map(decimal_pair, flow._weights))
    mean = Decimal(flow._mean)
    for digits in DIGITS:
        start = perf_counter()
        with localcontext(prec=digits):
            cutoffs = CUTOFFS if digits == DIGITS[-1] else (cutoff,)
            spectra[digits] = decimal_spectra(poles, weights, mean, digits, cutoffs)
        print(f"Decimal {digits} digits: {perf_counter() - start:.2f} s", flush=True)

    with localcontext(prec=DIGITS[-1]):
        ref = spectra[DIGITS[-1]][CUTOFFS[-1]]
        print("\nConvergence in cutoff, weighted discrepancy to J=2048")
        for j, values in spectra[DIGITS[-1]].items():
            print(f"J={j:4}: {float(discrepancy(values, ref)[1]):.3e}")
        print(f"Float64 J=512 vs J=2048: {float(discrepancy(double[cutoff], double[CUTOFFS[-1]])[1]):.3e}")
        print("\nMethod                    max |delta c_n|  weighted discrepancy    inverse residual  monotone")
        comparisons = [
            ("quadrature", quadrature),
            ("float64 direct", double[cutoff]),
            ("float64 recurrence", double_recurrence),
        ]
        comparisons += [(f"Decimal {d} digits", spectra[d][cutoff]) for d in DIGITS]
        for label, spectrum in comparisons:
            maximum, weighted = discrepancy(spectrum, ref)
            residual, monotone = inverse_error(flow, spectrum)
            print(f"{label:25} {float(maximum):15.3e} {float(weighted):21.3e} {residual:19.3e}  {monotone}")

        normalized = tuple(value / flow._scale for value in (a, b, c))
        refined = refined_primitive(*normalized, flow._poles, DIGITS[-1])[:3]
        refined_spectrum = decimal_spectra(*refined, DIGITS[-1], (cutoff,))[cutoff]
        _, weighted = discrepancy(refined_spectrum, ref)
        residual, monotone = inverse_error(flow, refined_spectrum, refined)
        print(f"\nRefining roots, residues and mean: {weighted:.3E} weighted discrepancy")
        print(f"After casting refined primitive and spectrum to float64: {residual:.3e} rad, monotone={monotone}")


if __name__ == "__main__":
    main()
