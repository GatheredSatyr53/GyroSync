"""Build the biharmonic synchronization staircase without quadrature."""

import argparse
from fractions import Fraction
from functools import lru_cache
from math import isfinite, tau
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from analysis.locking_edges import locking_edges
from analysis.rotation_number import rotation_number
from models.biharmonic import BiharmonicModel
from operators.fourier_flow import square_wave_map


_CURVE = "#245583"
_LOCK = "#087b67"


def plot_staircase(detunings, rotations, plateaus, parameters: str, output: Path) -> None:
    widest = sorted(plateaus, key=lambda item: item[2] - item[1], reverse=True)[:3]
    zooms = sorted(widest, key=lambda item: item[1])
    figure = Figure(figsize=(11, 7 if zooms else 4.8), layout="constrained")
    grid = figure.add_gridspec(2, len(zooms), height_ratios=(2, 1)) if zooms else None
    overview = figure.add_subplot(grid[0, :] if zooms else 111)
    figure.suptitle("Лестница синхронизации бигармонического уравнения", fontsize=16, weight="bold")
    overview.set_title(parameters, fontsize=10, loc="left")
    overview.plot(detunings, rotations, color=_CURVE, lw=1.5, label="Число вращения")
    for index, (lock, left, right) in enumerate(plateaus):
        overview.hlines(
            float(lock), left, right, color=_LOCK, lw=2.8,
            label="Интервал захвата" if index == 0 else None, zorder=3,
        )
    overview.set(
        xlim=(detunings[0], detunings[-1]), xlabel=r"Расстройка $\Omega$, Гц",
        ylabel=r"$\rho$, обороты за период",
    )
    overview.legend(loc="upper left", frameon=False)
    overview.grid(alpha=0.2)

    for column, (lock, left, right) in enumerate(zooms):
        axis = figure.add_subplot(grid[1, column])
        pad = max(2.0, 0.65 * (right - left))
        lo, hi = max(detunings[0], left - pad), min(detunings[-1], right + pad)
        visible = (detunings >= lo) & (detunings <= hi)
        offset = rotations[visible] - float(lock)
        axis.plot(detunings[visible], offset, color=_CURVE, lw=1.4)
        axis.axvspan(left, right, color=_LOCK, alpha=0.12, linewidth=0)
        axis.hlines(0, left, right, color=_LOCK, lw=2.6, zorder=3)
        axis.set(
            xlim=(lo, hi), xlabel=r"$\Omega$, Гц",
            title=rf"$\rho={lock}$" + f"    {left:.4f} … {right:.4f} Гц",
        )
        if column == 0:
            axis.set_ylabel(r"Отклонение от $p/q$")
        axis.grid(alpha=0.2)
    figure.savefig(output, dpi=180, facecolor="white")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--omega-min", type=float, default=-25.0, help="Minimum detuning in Hz")
    parser.add_argument("--omega-max", type=float, default=275.0, help="Maximum detuning in Hz")
    parser.add_argument("--drive", type=float, default=6000.0, help="Drive amplitude in Hz")
    parser.add_argument("--coupling", type=float, default=300.0, help="First harmonic in Hz")
    parser.add_argument("--second", type=float, default=100.0, help="Second harmonic in Hz")
    parser.add_argument("--period", type=float, default=0.004, help="Drive period in seconds")
    parser.add_argument("--points", type=int, default=1201)
    parser.add_argument("--periods", type=int, default=3000, help="Measured periods per detuning")
    parser.add_argument("--transient", type=int, default=300, help="Discarded periods")
    parser.add_argument("--max-order", type=int, default=128)
    parser.add_argument("--phase-tol", type=float, default=1e-12)
    parser.add_argument(
        "--locks", type=Fraction, nargs="+",
        default=tuple(map(Fraction, ("0", "1/4", "1/3", "1/2", "2/3", "3/4", "1"))),
    )
    parser.add_argument("--lock-span", type=float, default=12.0, help="Edge-search half-width in Hz")
    parser.add_argument("--phase-points", type=int, default=128, help="Phase samples for locating extrema")
    parser.add_argument("--edge-tol", type=float, default=1e-8, help="Edge root tolerance in Hz")
    parser.add_argument("--output", type=Path, default=Path("laurent_staircase.png"))
    args = parser.parse_args()
    if not (
        all(map(isfinite, (args.omega_min, args.omega_max, args.coupling, args.second)))
        and args.omega_min < args.omega_max
    ):
        parser.error("Use finite frequencies and increasing detuning limits")
    if not all(isfinite(x) and x > 0 for x in (
        args.drive, args.period, args.phase_tol, args.lock_span, args.edge_tol,
    )):
        parser.error("Use a positive finite drive, period, tolerances and search span")
    if args.points < 2 or args.phase_points < 8 or min(args.periods, args.max_order) < 1 or args.transient < 0:
        parser.error("Use at least two detunings, eight phases, a positive order and periods, and a nonnegative transient")

    @lru_cache(maxsize=256)
    def make_map(detuning: float):
        model = BiharmonicModel(
            tau * detuning, tau * args.drive, tau * args.coupling, args.period, tau * args.second,
        )
        try:
            return square_wave_map(
                model.drifts, model.omega_l, model.omega_2, model.period,
                max_order=args.max_order, phase_tolerance=args.phase_tol,
                coefficient_method="laurent-mobius", allow_integral_fallback=False,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"At detuning {detuning:.12g} Hz: {exc}") from exc

    try:
        plateaus = []
        for lock in sorted(set(args.locks)):
            center = float(lock) / args.period
            span = min(args.lock_span, center - args.omega_min, args.omega_max - center)
            if span <= 0:
                continue
            left, right = locking_edges(make_map, lock, args.period, span, args.phase_points, args.edge_tol)
            if left is None or right is None or right - left <= 2 * args.edge_tol:
                print(f"rho = {lock}: width unresolved in the search window", flush=True)
                continue
            plateaus.append((lock, left, right))
            print(f"rho = {lock}: [{left:.9f}, {right:.9f}] Hz, width {right - left:.9g} Hz", flush=True)

        detunings = np.linspace(args.omega_min, args.omega_max, args.points)
        rotations = np.array([
            rotation_number(make_map(float(detuning)), args.periods, args.transient).rho
            for detuning in detunings
        ])
    except RuntimeError as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    parameters = (
        f"Лоран–Мёбиус  ·  ΩB = {args.drive:g} Гц  ·  b = {args.coupling:g} Гц  ·  "
        f"c = {args.second:g} Гц  ·  TB = {1000 * args.period:g} мс"
    )
    plot_staircase(detunings, rotations, plateaus, parameters, args.output)
    print(f"{args.points} detunings, {2 * make_map.cache_info().misses} half-flow setups. Saved {args.output}")


if __name__ == "__main__":
    main()
