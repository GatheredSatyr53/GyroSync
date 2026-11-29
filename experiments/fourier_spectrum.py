import argparse
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite, tau
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np

from models.biharmonic import biharmonic_rhs
from operators.fourier_flow import (
    COEFFICIENT_METHODS, CoefficientMethod, DEFAULT_QUADRATURE_TOLERANCE, FourierFlow,
)
from operators.integral_flow import IntegralFlow, velocity_extrema


TOLERANCES = (1e-6, 1e-10, 1e-12)


@dataclass(frozen=True)
class Spectrum:
    coefficients: np.ndarray
    errors: np.ndarray
    reference_error: float
    fallback_reason: str | None


def measure(
    a: float, b: float, c: float, order: int, points: int,
    quadrature_tolerance: float = DEFAULT_QUADRATURE_TOLERANCE,
    *, coefficient_method: CoefficientMethod = "quadrature",
) -> Spectrum:
    frequencies = tuple(tau * value for value in (a, b, c))
    flow = FourierFlow(
        *frequencies, order, coefficient_tolerance=quadrature_tolerance,
        coefficient_method=coefficient_method,
    )
    if not flow.inverse_coefficients:
        raise RuntimeError(f"Spectrum unavailable for {(a, b, c)} Hz: {flow.fallback_reason}")
    mean, *coefficients = flow.inverse_coefficients
    coefficients = np.array(coefficients)
    time = tau * np.arange(points) / points

    # Invert the analytic coordinate by bisection independently of the
    # Fourier coefficients.
    left, right = np.zeros(points), np.full(points, tau)
    for _ in range(53):
        mid = (left + right) / 2
        below = flow._coordinate(mid) < time
        left = np.where(below, mid, left)
        right = np.where(below, right, mid)
    inverse = (left + right) / 2

    # Check the analytic inverse against the integral flow at signed times.
    indices = np.arange(32) * points // 32
    integral = IntegralFlow(*frequencies)
    signed_times = time[indices] * flow._slope / flow._scale
    reference = np.array([integral.step(0, t) for t in signed_times])
    reference_error = float(np.max(np.abs(reference - inverse[indices])))

    approximation = time + mean.real
    errors = np.full(order + 1, np.nan)
    errors[0] = np.max(np.abs(approximation - inverse))
    for harmonic, coefficient in enumerate(coefficients, start=1):
        approximation += 2 * np.real(coefficient * np.exp(1j * harmonic * time))
        errors[harmonic] = np.max(np.abs(approximation - inverse))
    coefficients = np.pad(coefficients, (0, order - len(coefficients)), constant_values=np.nan)
    return Spectrum(coefficients, errors, reference_error, flow.fallback_reason)


def required_order(errors: np.ndarray, tolerance: float) -> str:
    errors = errors[np.isfinite(errors)]
    # Require the tolerance to hold through the largest available truncation.
    eligible = np.flatnonzero(np.maximum.accumulate(errors[::-1])[::-1] <= tolerance)
    return str(eligible[0]) if eligible.size else f">{len(errors) - 1}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot and measure the inverse Fourier spectrum.")
    parser.add_argument("--max-order", type=int, default=128)
    parser.add_argument("--time-points", type=int, default=8192)
    parser.add_argument("--coefficient-method", choices=COEFFICIENT_METHODS, default="quadrature")
    parser.add_argument("--coefficient-tol", "--quad-tol", type=float, default=DEFAULT_QUADRATURE_TOLERANCE)
    parser.add_argument("--output", type=Path, default=Path("fourier_spectrum.png"))
    args = parser.parse_args()
    if args.max_order < 16 or args.time_points < max(512, 4 * args.max_order):
        parser.error("Use at least 16 harmonics and max(512, 4 * order) time points")
    if not isfinite(args.coefficient_tol) or args.coefficient_tol <= 0:
        parser.error("Use a positive finite coefficient tolerance")

    a, b, c = 6000, 300, 100
    detunings = (0, 62, 123, 125, 187, 249, 253)
    working = [(detuning + sign * a, b, c) for detuning in detunings for sign in (1, -1)]
    sweeps = [
        ("Дрейф a\nb = 300 Гц, c = 100 Гц", [(x, b, c, f"{x} Гц") for x in (3000, a, 12000)]),
        ("Первая гармоника b\na = 6000 Гц, c = 100 Гц", [(a, x, c, f"{x} Гц") for x in (150, b, 600)]),
        ("Вторая гармоника c\na = 6000 Гц, b = 300 Гц", [(a, b, x, f"{x} Гц") for x in (0, c, 200)]),
    ]
    threshold = max(-biharmonic_rhs(phi, 0, b, c) for phi in velocity_extrema(b, c))
    gaps = (0.10, 0.03, 0.01, 0.001, 0.0001)
    near = [(threshold * (1 + gap), b, c, f"{100 * gap:g}%") for gap in gaps]

    @lru_cache(maxsize=None)
    def spectrum(a: float, b: float, c: float) -> Spectrum:
        return measure(
            a, b, c, args.max_order, args.time_points, args.coefficient_tol,
            coefficient_method=args.coefficient_method,
        )

    def print_row(label: str, errors: np.ndarray, diagnostic: str = "") -> None:
        orders = " ".join(f"{required_order(errors, tol):>9}" for tol in TOLERANCES)
        if np.isfinite(errors[-1]):
            final_error = f"{errors[-1]:.3g}"
        else:
            final_error = "n/a"
            diagnostic = f"N computed: {np.count_nonzero(np.isfinite(errors)) - 1}; {diagnostic}"
        print(f"{label:<24} {orders} {final_error:>12}   {diagnostic}")

    figure = Figure(figsize=(14, 8), layout="constrained")
    axes = figure.subplots(2, 3).ravel()
    figure.suptitle("Бигармонический гироскоп · спектр обратной функции", fontsize=17)
    harmonics = np.arange(1, args.max_order + 1)
    reference_errors = []

    def plot_spectrum(axis, values: np.ndarray, label: str) -> None:
        axis.semilogy(harmonics, np.where(values > 0, values, np.nan), label=label)

    print(f"Fourier coefficients: {args.coefficient_method}")
    print(f"Positive equilibrium threshold: {threshold:.9f} Hz")
    print(f"{'Case':<24} {'N (1e-6)':>9} {'N (1e-10)':>9} {'N (1e-12)':>9} {'error at max':>12}")
    for sign, label in ((1, "a > 0"), (-1, "a < 0")):
        group = [spectrum(*case) for case in working if sign * case[0] > 0]
        reference_errors.extend(item.reference_error for item in group)
        envelope = np.max([np.abs(item.coefficients) for item in group], axis=0)
        plot_spectrum(axes[0], envelope, label)
        print_row(f"Working {label}", np.max([item.errors for item in group], axis=0))
    axes[0].set_title("Рабочие полупериоды\nМаксимум по семи расстройкам")
    print(f"Working inverse discrepancy vs IntegralFlow: {max(reference_errors):.3g} rad")

    for axis, (title, cases) in zip(axes[1:4], sweeps):
        axis.set_title(title)
        for aa, bb, cc, label in cases:
            item = spectrum(aa, bb, cc)
            plot_spectrum(axis, np.abs(item.coefficients), label)
            print_row(f"a={aa} b={bb} c={cc}", item.errors, f"ref {item.reference_error:.3g} rad")

    axes[4].set_title("Вблизи равновесия\nПревышение порогового дрейфа")
    axes[5].set_title("Вблизи равновесия\nМаксимальная ошибка усечения")
    for aa, bb, cc, label in near:
        item = spectrum(aa, bb, cc)
        plot_spectrum(axes[4], np.abs(item.coefficients), label)
        axes[5].semilogy(np.arange(args.max_order + 1), item.errors, label=label)
        status = item.fallback_reason or "spectral"
        print_row(f"Above threshold by {label}", item.errors, f"{status}; ref {item.reference_error:.3g} rad")

    for axis in axes:
        axis.grid(True, which="major", alpha=0.25)
        axis.legend(loc="upper right", fontsize=9)
    for axis in axes[:5]:
        axis.set_xlabel("Номер гармоники n")
        axis.set_ylabel("|cₙ|, рад")
        axis.set_ylim(1e-16, 5)
    for axis in axes[:4]:
        axis.set_xlim(1, min(24, args.max_order))
    axes[5].set_xlabel("Число сохранённых гармоник N")
    axes[5].set_ylabel("Ошибка, рад")
    for tolerance in TOLERANCES:
        axes[5].axhline(tolerance, color="0.5", ls=":", lw=0.8)

    figure.savefig(args.output, dpi=170)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
