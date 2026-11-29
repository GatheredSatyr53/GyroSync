import argparse
from collections import Counter
from math import isfinite, tau
from pathlib import Path

from matplotlib import colormaps
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import Figure
import numpy as np

from analysis.rotation_number import attracting_lock, rotation_number
from models.biharmonic import BiharmonicModel
from operators.fourier_flow import COEFFICIENT_METHODS, DEFAULT_QUADRATURE_TOLERANCE
from operators.fourier_flow import square_wave_map as fourier_map
from operators.integral_flow import square_wave_map


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan for attracting synchronization tongues.")
    parser.add_argument("--omega-min", type=float, default=-25.0, help="Minimum detuning in Hz")
    parser.add_argument("--omega-max", type=float, default=275.0, help="Maximum detuning in Hz")
    parser.add_argument("--coupling-max", type=float, default=300.0, help="Maximum first harmonic in Hz")
    parser.add_argument("--drive", type=float, default=6000.0, help="Drive amplitude in Hz")
    parser.add_argument("--second", type=float, default=100.0, help="Second harmonic in Hz")
    parser.add_argument("--period", type=float, default=0.004, help="Drive period in seconds")
    parser.add_argument("--omega-points", type=int, default=41)
    parser.add_argument("--coupling-points", type=int, default=25)
    parser.add_argument("--periods", type=int, default=60, help="Measured periods after transient")
    parser.add_argument("--transient", type=int, default=80, help="Discarded periods")
    parser.add_argument("--q-max", type=int, default=8, help="Largest cycle length to check")
    parser.add_argument("--flow", choices=("integral", "fourier"), default="integral")
    parser.add_argument("--order", type=int, help="Override adaptive selection with a fixed Fourier order")
    parser.add_argument("--max-order", type=int, default=128, help="Largest adaptive Fourier order")
    parser.add_argument("--phase-tol", type=float, help="Inverse tolerance in rad (adaptive default: 1e-12)")
    parser.add_argument("--coefficient-method", choices=COEFFICIENT_METHODS, default="quadrature")
    parser.add_argument("--coefficient-tol", "--quad-tol", type=float, default=DEFAULT_QUADRATURE_TOLERANCE)
    parser.add_argument("--output", type=Path, default=Path("synchronization_map.png"))
    args = parser.parse_args()
    if not args.omega_min < args.omega_max or not args.coupling_max > 0:
        parser.error("Use increasing detuning limits and a positive coupling limit")
    if min(args.omega_points, args.coupling_points) < 2:
        parser.error("Use at least two samples on each axis")
    if min(args.periods, args.q_max) < 1 or args.transient < 0:
        parser.error("Use positive --periods and --q-max and nonnegative --transient")
    if args.max_order < 1 or (args.order is not None and args.order < 1):
        parser.error("Fourier orders must be positive")
    tolerances = [args.coefficient_tol] if args.phase_tol is None else [args.coefficient_tol, args.phase_tol]
    if any(not isfinite(value) or value <= 0 for value in tolerances):
        parser.error("Fourier tolerances must be positive and finite")

    detunings = np.linspace(args.omega_min, args.omega_max, args.omega_points)
    couplings = np.linspace(0, args.coupling_max, args.coupling_points)
    shape = (len(couplings), len(detunings))
    rotations = np.empty(shape)
    lock_periods = np.full(shape, np.nan)
    fallback_counts = Counter()

    for row, coupling in enumerate(couplings):
        for column, detuning in enumerate(detunings):
            model = BiharmonicModel(
                tau * detuning, tau * args.drive, tau * coupling, args.period, tau * args.second,
            )
            if args.flow == "fourier":
                advance = fourier_map(
                    model.drifts, model.omega_l, model.omega_2, model.period, args.order,
                    phase_tolerance=args.phase_tol, coefficient_method=args.coefficient_method,
                    coefficient_tolerance=args.coefficient_tol,
                    max_order=args.max_order, fallback_counts=fallback_counts,
                )
            else:
                advance = square_wave_map(model.drifts, model.omega_l, model.omega_2, model.period)
            result = rotation_number(advance, args.periods, args.transient)
            rotations[row, column] = result.rho
            lock = attracting_lock(advance, result, args.q_max)
            if lock is not None:
                lock_periods[row, column] = lock.denominator

    fig = Figure(figsize=(11, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2)
    rotation_image = left.pcolormesh(detunings, couplings, rotations, shading="nearest")
    fig.colorbar(rotation_image, ax=left, label="Turns per drive period")
    palette = colormaps["plasma"].resampled(args.q_max)
    bounds = np.arange(args.q_max + 1) + 0.5
    lock_image = right.pcolormesh(
        detunings, couplings, lock_periods, shading="nearest",
        cmap=palette, norm=BoundaryNorm(bounds, palette.N),
    )
    ticks = np.unique(np.linspace(1, args.q_max, min(8, args.q_max), dtype=int))
    fig.colorbar(lock_image, ax=right, ticks=ticks, label="Cycle length q")
    left.set_title("Rotation number")
    right.set_title("Detected attracting locks")
    for axis in (left, right):
        axis.set_xlabel("Detuning, Hz")
        axis.set_ylabel("First harmonic, Hz")
    fig.savefig(args.output, dpi=150)
    print(f"Detected locks at {np.count_nonzero(np.isfinite(lock_periods))}/{rotations.size} points")
    if args.flow == "fourier":
        print(f"IntegralFlow fallbacks: {fallback_counts.total()}/{2 * rotations.size} half-period setups")
        for reason, count in fallback_counts.most_common():
            print(f"  {reason}: {count}")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
