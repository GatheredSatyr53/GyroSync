"""Measure quadrature and controlled Laurent initialization near equilibrium."""

import argparse
from math import isfinite, tau
from statistics import median
from time import perf_counter

import numpy as np

from models.biharmonic import biharmonic_rhs
from operators.fourier_flow import DEFAULT_COEFFICIENT_TOLERANCE, FourierFlow
from operators.integral_flow import velocity_extrema


def sampled_residual(flow: FourierFlow, coefficients) -> float:
    count = max(1024, 16 * len(coefficients))
    phase = tau * (np.arange(count) + 0.5) / count
    coordinate = flow._coordinate(phase)
    power = exponent = np.exp(1j * coordinate)
    residual = coordinate - phase + flow._mean
    for coefficient in coefficients:
        residual += 2 * (coefficient * power).real
        power = power * exponent
    return float(np.max(np.abs(residual)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gaps", type=float, nargs="+", default=(0.01, 0.001, 0.0001))
    parser.add_argument("--max-order", type=int, default=4096)
    parser.add_argument("--phase-tol", type=float, default=1e-12)
    args = parser.parse_args()
    if args.max_order < 1 or any(not isfinite(x) or x <= 0 for x in (*args.gaps, args.phase_tol)):
        parser.error("Use a positive order and positive finite gaps and tolerance")

    b, c = 300.0, 100.0
    threshold = max(-biharmonic_rhs(phi, 0, b, c) for phi in velocity_extrema(b, c))
    print(f"threshold = {threshold:.12f} Hz, phase tolerance = {args.phase_tol:g} rad", flush=True)
    for gap in args.gaps:
        parameters = (threshold * (1 + gap), b, c)
        adaptive = FourierFlow(*parameters, max_order=args.max_order, phase_tolerance=args.phase_tol)
        minimum_order = adaptive.selected_order
        if minimum_order is None:
            print(f"{gap:.3%}: quadrature order not found ({adaptive.fallback_reason})", flush=True)
            continue
        # Time both methods at a common order with some room below the
        # tolerance. Their answers need not cross the tolerance at the same n.
        order = min(args.max_order, minimum_order + max(4, minimum_order // 50))
        quad_times = []
        for _ in range(3):
            start = perf_counter()
            quadrature = FourierFlow(*parameters, order, phase_tolerance=args.phase_tol)
            quad_times.append(perf_counter() - start)
        print(
            f"{gap:.3%}: N_min_quad={minimum_order}, N={order}, quadrature setup={median(quad_times):.4g} s, "
            f"inverse residual={quadrature.inverse_error:.3g} rad",
            flush=True,
        )

        start = perf_counter()
        laurent = FourierFlow(
            *parameters, order, phase_tolerance=args.phase_tol, coefficient_method="laurent-mobius",
        )
        elapsed = perf_counter() - start
        backend = laurent._mobius
        print(f"  Laurent setup={elapsed:.4g} s, inverse residual={laurent.inverse_error}", flush=True)
        if laurent.fallback_reason or backend is None:
            print(f"  fallback: {laurent.fallback_reason}", flush=True)
        if backend is None or not backend.coefficients:
            continue

        spectrum = np.array(backend.coefficients)
        # Use the same refined primitive for an independent integration check.
        reference = laurent._quadrature(len(spectrum), DEFAULT_COEFFICIENT_TOLERANCE)
        double_delta = 2 * np.sum(np.abs(spectrum - backend.float_coefficients))
        print(
            f"  J_max={backend.max_cutoff}, max binomial degree={backend.max_degree}, "
            f"Decimal harmonics={backend.decimal_count}/{len(spectrum)}, "
            f"weighted difference vs float64-only={double_delta:.3g}, "
            f"float64-only inverse residual={sampled_residual(laurent, backend.float_coefficients):.3g} rad",
            flush=True,
        )
        if reference is not None:
            print(f"  weighted difference vs matched quadrature={2 * np.sum(np.abs(spectrum - reference)):.3g}")
        else:
            print("  matched quadrature did not pass its convergence check")


if __name__ == "__main__":
    main()
