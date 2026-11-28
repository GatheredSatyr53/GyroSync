import argparse
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from functools import lru_cache
from math import isfinite, tau
from statistics import median
from time import perf_counter

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from analysis.rotation_number import rotation_number
from models.biharmonic import BiharmonicModel
from operators.fourier_flow import DEFAULT_QUADRATURE_TOLERANCE, FourierFlow
from operators.integral_flow import IntegralFlow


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Fourier truncation against IntegralFlow.")
    parser.add_argument("--orders", type=int, nargs="+", default=(4, 8, 16, 32, 64, 128))
    parser.add_argument("--adaptive", action="store_true", help="Also benchmark adaptive Fourier order")
    parser.add_argument("--max-order", type=int, default=128, help="Largest adaptive Fourier order")
    parser.add_argument("--phase-tol", type=float, help="Inverse tolerance in rad (adaptive default: 1e-12)")
    parser.add_argument("--quad-tol", type=float, default=DEFAULT_QUADRATURE_TOLERANCE)
    parser.add_argument("--omegas", type=float, nargs="+", default=(0, 62, 123, 125, 187, 249, 253))
    parser.add_argument("--drive", type=float, default=6000.0, help="Drive amplitude in Hz")
    parser.add_argument("--coupling", type=float, default=300.0, help="First harmonic in Hz")
    parser.add_argument("--second", type=float, default=100.0, help="Second harmonic in Hz")
    parser.add_argument("--period", type=float, default=0.004, help="Drive period in seconds")
    parser.add_argument("--periods", type=int, default=200, help="Measured periods after transient")
    parser.add_argument("--transient", type=int, default=80, help="Discarded periods")
    parser.add_argument("--phase-points", type=int, default=128)
    parser.add_argument("--locks", type=Fraction, nargs="+", default=(Fraction(0), Fraction(1, 2), Fraction(1)))
    parser.add_argument("--lock-span", type=float, default=12.0, help="Half-width of each search window in Hz")
    parser.add_argument("--edge-tol", type=float, default=1e-7, help="Detuning root tolerance in Hz")
    args = parser.parse_args()
    if min(min(args.orders), args.max_order, args.periods) < 1 or args.transient < 0 or args.phase_points < 8:
        parser.error("Use positive orders and periods, a nonnegative transient and at least eight phases")
    tolerances = [args.quad_tol] if args.phase_tol is None else [args.quad_tol, args.phase_tol]
    if not all(isfinite(x) and x > 0 for x in (args.period, args.lock_span, args.edge_tol, *tolerances)):
        parser.error("Use a positive finite drive period, search span and tolerances")

    half_period = args.period / 2
    phases = tuple(tau * i / args.phase_points for i in range(args.phase_points))

    print("flow       step (us)   map setup (ms)    max phase (rad)     max |delta rho|    max edge (Hz)")
    fixed_and_adaptive_orders = (*args.orders, None) if args.adaptive else args.orders
    for run, order in enumerate((None, *fixed_and_adaptive_orders)):
        reference = run == 0
        fallbacks = Counter()
        selected_orders = Counter()

        def make_map(detuning: float) -> Callable[[float], float]:
            model = BiharmonicModel(
                tau * detuning, tau * args.drive, tau * args.coupling, args.period, tau * args.second,
            )
            if reference:
                first, second = (IntegralFlow(a, model.omega_l, model.omega_2) for a in model.drifts)
            else:
                first, second = (
                    FourierFlow(
                        a, model.omega_l, model.omega_2, order,
                        phase_tolerance=args.phase_tol, quadrature_tolerance=args.quad_tol,
                        max_order=args.max_order,
                    )
                    for a in model.drifts
                )
                fallbacks.update(flow.fallback_reason for flow in (first, second) if flow.fallback_reason)
                selected_orders.update(
                    flow.selected_order for flow in (first, second) if flow.selected_order is not None
                )

            def advance(phi: float) -> float:
                return second.step(first.step(phi, half_period), half_period)

            return advance

        setup_times = []
        step_times = []
        phase_results = []
        rotations = []
        for detuning in args.omegas:
            start = perf_counter()
            advance = make_map(detuning)
            setup_times.append(perf_counter() - start)
            trials = []
            for _ in range(5):
                start = perf_counter()
                outputs = [advance(phi) for phi in phases]
                trials.append((perf_counter() - start) / (2 * len(phases)))
            step_times.append(median(trials))
            phase_results.extend(outputs)
            rotations.append(rotation_number(advance, args.periods, args.transient).rho)

        edges = [
            locking_edges(make_map, lock, args.period, args.lock_span, args.phase_points, args.edge_tol)
            for lock in args.locks
        ]

        label = "Integral" if reference else "Adaptive" if order is None else str(order)
        timing = f"{label:>8} {1e6 * median(step_times):11.3f} {1e3 * median(setup_times):16.3f}"
        if reference:
            reference_phases = np.array(phase_results)
            reference_rotations = np.array(rotations)
            reference_edges = edges
            print(timing, flush=True)
        else:
            phase_error = np.max(np.abs(phase_results - reference_phases))
            rotation_error = np.max(np.abs(rotations - reference_rotations))
            edge_errors = [
                abs(value - reference)
                for pair, ref_pair in zip(edges, reference_edges)
                for value, reference in zip(pair, ref_pair)
                if value is not None and reference is not None
            ]
            edge_error = f"{max(edge_errors):.3g}" if edge_errors else "n/a"
            print(f"{timing} {phase_error:18.3g} {rotation_error:19.3g} {edge_error:>16}", flush=True)

        for lock, (left, right) in zip(args.locks, edges):
            if left is None or right is None:
                print(f"         {lock}: edge could not be bracketed")
            elif right - left <= 2 * args.edge_tol:
                print(f"         {lock}: width unresolved near {(left + right) / 2:.9f} Hz")
            else:
                print(f"         {lock}: [{left:.9f}, {right:.9f}] Hz")
        if fallbacks:
            print(f"         IntegralFlow fallbacks during setup: {dict(fallbacks)}")
        if not reference and order is None:
            print(f"         Selected orders during setup: {dict(sorted(selected_orders.items()))}")


if __name__ == "__main__":
    main()
