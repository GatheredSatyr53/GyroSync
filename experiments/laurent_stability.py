"""Check spectral convergence and periodic-orbit multipliers without quadrature."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import tau

import numpy as np
from scipy.optimize import brentq

from models.biharmonic import BiharmonicModel
from operators.fourier_flow import FourierFlow


PERIOD = 0.004
LOCKS = tuple(map(Fraction, ("0", "1/4", "1/3", "1/2", "2/3", "3/4", "1")))
TOLERANCES = (1e-10, 1e-12, 1e-14)
PHASE_GRID = np.linspace(0, tau, 129)
ROOT_TOLERANCE = 5e-13

ReturnMap = Callable[[float], tuple[float, float]]


@dataclass(frozen=True)
class Edge:
    detuning: float
    phase: float
    residual: float
    multiplier: float
    curvature: float
    detuning_slope: float


@lru_cache(maxsize=512)
def half_flows(detuning: float, tolerance: float) -> tuple[FourierFlow, FourierFlow]:
    model = BiharmonicModel(tau * detuning, 6000 * tau, 300 * tau, PERIOD, 100 * tau)
    first, second = (
        FourierFlow(
            drift, model.omega_l, model.omega_2, phase_tolerance=tolerance,
            coefficient_tolerance=tolerance / 5, coefficient_method="laurent-mobius",
            allow_integral_fallback=False,
        )
        for drift in model.drifts
    )
    return first, second


def return_map(detuning: float, lock: Fraction, tolerance: float) -> ReturnMap:
    first, second = half_flows(detuning, tolerance)
    duration = PERIOD / 2

    def evaluate(phase: float) -> tuple[float, float]:
        state, multiplier = phase, 1.0
        for _ in range(lock.denominator):
            state, d1 = first.step_with_derivative(state, duration)
            state, d2 = second.step_with_derivative(state, duration)
            multiplier *= d1 * d2
        return state - phase - lock.numerator * tau, multiplier

    return evaluate


def phase_zeros(function: Callable[[float], float]) -> list[float]:
    values = [function(phase) for phase in PHASE_GRID]
    roots = []
    for left, right, a, b in zip(PHASE_GRID[:-1], PHASE_GRID[1:], values[:-1], values[1:], strict=True):
        if a == 0:
            roots.append(float(left))
        elif a * b < 0:
            roots.append(brentq(function, left, right, xtol=ROOT_TOLERANCE))
    return roots


def lock_edges(lock: Fraction, tolerance: float) -> tuple[Edge, Edge]:
    center = float(lock) / PERIOD

    @lru_cache(maxsize=None)
    def extrema(detuning: float) -> tuple[tuple[float, float], tuple[float, float]]:
        evaluate = return_map(detuning, lock, tolerance)
        critical = phase_zeros(lambda phase: evaluate(phase)[1] - 1)
        if not critical:
            raise RuntimeError(f"No critical phases found for {lock} at {detuning:g} Hz")
        pairs = [(evaluate(phase)[0], phase) for phase in critical]
        return min(pairs), max(pairs)

    edges = []
    for index in (1, 0):
        # The left edge has max G = 0 and the right edge min G = 0.
        detuning = brentq(lambda x: extrema(x)[index][0], center - 12, center + 12, xtol=ROOT_TOLERANCE)
        _, phase = extrema(detuning)[index]
        evaluate = return_map(detuning, lock, tolerance)
        residual, multiplier = evaluate(phase)
        phase_step = 1e-3
        curvature = (evaluate(phase + phase_step)[1] - evaluate(phase - phase_step)[1]) / (2 * phase_step)
        detuning_step = 1e-4
        above = return_map(detuning + detuning_step, lock, tolerance)(phase)[0]
        below = return_map(detuning - detuning_step, lock, tolerance)(phase)[0]
        edges.append(Edge(detuning, phase, residual, multiplier, curvature, (above - below) / (2 * detuning_step)))
    return tuple(edges)


def check_lock(lock: Fraction, tolerance: float) -> tuple[Edge, Edge]:
    left, right = lock_edges(lock, tolerance)
    midpoint = (left.detuning + right.detuning) / 2
    evaluate = return_map(midpoint, lock, tolerance)
    roots = phase_zeros(lambda phase: evaluate(phase)[0])
    returns = [evaluate(phase) for phase in roots]
    stable = [mu for _, mu in returns if 0 < mu < 1]
    unstable = [mu for _, mu in returns if mu > 1]
    if (
        right.detuning <= left.detuning
        or len(stable) != lock.denominator or len(unstable) != lock.denominator
        or max(abs(residual) for residual, _ in returns) > 1e-11
        or any(abs(edge.residual) > 1e-11 or abs(edge.multiplier - 1) > 1e-11 for edge in (left, right))
        or not left.curvature < 0 < right.curvature
        or min(left.detuning_slope, right.detuning_slope) <= 0
    ):
        raise RuntimeError(f"Periodic return or boundary test failed for {lock} at epsilon={tolerance:g}")
    orders = tuple(flow.selected_order for flow in half_flows(midpoint, tolerance))
    print(
        f"{lock!s:>3} eps={tolerance:.0e} N={orders} "
        f"[{left.detuning:.12f}, {right.detuning:.12f}] "
        f"width={right.detuning - left.detuning:.12g} Hz "
        f"mu_stable=[{min(stable):.12f}, {max(stable):.12f}] "
        f"mu_unstable=[{min(unstable):.12f}, {max(unstable):.12f}]",
        flush=True,
    )
    for label, edge in (("left", left), ("right", right)):
        print(
            f"    {label:>5}: G={edge.residual:+.3e}, mu-1={edge.multiplier - 1:+.3e}, "
            f"G_phiphi={edge.curvature:+.6g}, G_Omega={edge.detuning_slope:+.6g}",
            flush=True,
        )
    return left, right


def main() -> None:
    quarter = Fraction(1, 4)
    cases = [check_lock(quarter, tolerance) for tolerance in TOLERANCES]
    reference = cases[-1]
    for tolerance, edges in zip(TOLERANCES[:-1], cases[:-1], strict=True):
        shifts = [edge.detuning - ref.detuning for edge, ref in zip(edges, reference, strict=True)]
        print(f"1/4 epsilon {tolerance:.0e} minus 1e-14: edge shifts {shifts[0]:+.3e}, {shifts[1]:+.3e} Hz")
    for lock in LOCKS:
        if lock != quarter:
            check_lock(lock, 1e-12)


if __name__ == "__main__":
    main()
