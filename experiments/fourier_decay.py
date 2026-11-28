"""Measure Fourier decay near the positive drift threshold, with an Adler control."""

import argparse
from dataclasses import dataclass
from math import acosh, ceil, cos, isfinite, pi, sin, sqrt, tau
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from scipy.integrate import quad, solve_ivp

from operators.integral_flow import velocity_extrema


GAPS = (0.1, 0.03, 0.01, 0.003, 0.001, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7)


@dataclass(frozen=True)
class Case:
    b: float
    c: float
    peak: float
    threshold: float
    curvature: float
    start: float

    @classmethod
    def from_harmonics(cls, b: float, c: float) -> "Case":
        scale = max(b, abs(c))
        b, c = b / scale, c / scale

        def g(phase: float) -> float:
            return b * sin(phase) + c * sin(2 * phase)

        peak = max(velocity_extrema(b, c), key=g)
        curvature = b * sin(peak) / 2 + 2 * c * sin(2 * peak)
        start = 7 * pi / 4 if c > 0 else 5 * pi / 4 if c < 0 else 3 * pi / 2
        return cls(b, c, peak, g(peak), curvature, start)

    def escape_height(self, gap: float) -> float:
        """Imaginary time to Im(phi) = infinity along phi = start + i y."""
        a = self.threshold * (1 + gap)
        z0 = np.exp(1j * self.start)

        def imaginary_time(r: float) -> float:
            # Integrate dt = z dz / (i P(z)) along z = z0 r, from r = 1 to 0.
            z = z0 * r
            if self.c == 0:
                polynomial = 0.5j * self.b * (z**2 - 1) + a * z
                return (z0 / polynomial).real
            polynomial = 0.5j * (self.c * (z**4 - 1) + self.b * (z**3 - z)) + a * z**2
            return (z0 * z / polynomial).real

        return quad(imaginary_time, 0, 1, epsabs=2e-13, epsrel=2e-13)[0]

    def velocity(self, offset: float | np.ndarray, gap: float) -> float | np.ndarray:
        # Offset from the maximum of g. Use g'(peak) = 0 to cancel the linear term.
        sine = np.sin(offset)
        one_minus_cos = 2 * np.sin(offset / 2)**2
        return (self.threshold * gap + self.b * sin(self.peak) * one_minus_cos
                + 2 * self.c * sin(2 * self.peak) * sine**2
                + 2 * self.c * cos(2 * self.peak) * one_minus_cos * sine)

    def spectrum(self, gap: float, period: float, points: int, tolerance: float) -> np.ndarray:
        # Sample one turn centered at a real phase in the fast part of the orbit.
        # The nonzero coefficients of d(phi - theta)/dtheta have magnitude n|c_n|.
        half = points // 2
        time = np.arange(half + 1) * (period / points)
        velocities = []
        for direction in (-1, 1):
            solution = solve_ivp(
                lambda _, y: direction * self.velocity(y, gap), (0, time[-1]),
                [(self.start - self.peak) % tau], method="DOP853", t_eval=time,
                rtol=tolerance, atol=tolerance / 32,
            )
            if not solution.success:
                raise RuntimeError(solution.message)
            velocities.append(self.velocity(solution.y[0], gap))
        samples = np.concatenate((velocities[0][:0:-1], velocities[1][:-1]))
        return np.abs(np.fft.rfft(samples, norm="forward")) * (period / tau)


@dataclass(frozen=True)
class Measurement:
    gap: float
    omega: float
    alpha: float
    escape_alpha: float
    window_difference: float
    resolution_difference: float
    max_spectrum_difference: float


def measure(case: Case, gap: float) -> Measurement:
    def reciprocal(offset: float) -> float:
        return 1 / case.velocity(offset, gap)

    period = quad(reciprocal, -pi, pi, points=[0], epsabs=2e-11, epsrel=2e-12)[0]
    omega = tau / period
    escape_alpha = omega * case.escape_height(gap)
    points = 1 << ceil(np.log2(max(1024, 64 / escape_alpha)))
    coarse = case.spectrum(gap, period, points, 2e-12)
    fine = case.spectrum(gap, period, 2 * points, 3e-14)[:len(coarse)]
    n = np.arange(len(coarse))
    scaled = n * escape_alpha
    primary = (scaled >= 6) & (scaled <= 11)
    later = (scaled >= 9) & (scaled <= 14)

    def fit(spectrum: np.ndarray, window: np.ndarray) -> float:
        values = spectrum[window]
        if len(values) < 2 or not np.all(np.isfinite(values) & (values > 0)):
            raise RuntimeError(f"Cannot fit the spectrum at delta = {gap:g}")
        return -np.polyfit(n[window], np.log(values), 1)[0]

    alpha = fit(fine, primary)
    if alpha <= 0:
        raise RuntimeError(f"No decay in the selected window at delta = {gap:g}")
    window_difference = abs(fit(fine, later) / alpha - 1)
    resolution_difference = abs(fit(coarse, primary) / alpha - 1)
    max_spectrum_difference = float(np.max(np.abs(coarse[primary] / fine[primary] - 1)))
    return Measurement(gap, omega, alpha, escape_alpha, window_difference,
                       resolution_difference, max_spectrum_difference)


def report(case: Case, gaps: tuple[float, ...], label: str) -> list[Measurement]:
    results = [measure(case, gap) for gap in gaps]
    print(f"\n{label}: scaled a_crit = {case.threshold:.12g}, kappa = {case.curvature:.12g}")
    print("      delta        alpha   alpha/sqrt(d)    alpha/omega   alpha/escape - 1    fit window    resolution    spectrum")
    for value in results:
        print(f"{value.gap:11.3g} {value.alpha:12.6g} {value.alpha/sqrt(value.gap):15.8f}"
              f" {value.alpha/value.omega:14.8f} {value.alpha/value.escape_alpha-1:18.3g}"
              f" {value.window_difference:13.3g} {value.resolution_difference:13.3g}"
              f" {value.max_spectrum_difference:9.3g}")
    counts = (len(results), 5) if len(results) > 5 else (len(results),)
    for count in counts:
        tail = results[-count:]
        slope = np.polyfit(np.log([x.gap for x in tail]), np.log([x.alpha for x in tail]), 1)[0]
        print(f"log-log slope, {count:2d} points: {slope:.8f}")
    if case.c == 0:
        error = max(abs(x.alpha / acosh(1 + x.gap) - 1) for x in results)
        print(f"Max relative error vs acosh(1 + delta): {error:.3g}")
    estimate = 2 * sqrt(case.curvature * case.threshold) * case.escape_height(0)
    print(f"Limit of escape estimate / sqrt(delta): {estimate:.10f}")
    return results


def plot(series: dict[str, list[Measurement]], output: Path) -> None:
    figure = Figure(figsize=(11, 4.8), layout="constrained")
    decay, scaled = figure.subplots(1, 2)
    for label, values in series.items():
        gaps = np.array([value.gap for value in values])
        alpha = np.array([value.alpha for value in values])
        escape = np.array([value.escape_alpha for value in values])
        line, = decay.loglog(100 * gaps, alpha, "o-", markersize=4, label=label)
        scaled.semilogx(100 * gaps, alpha / np.sqrt(gaps), "o-", markersize=4,
                       color=line.get_color(), label=label)
        scaled.semilogx(100 * gaps, escape / np.sqrt(gaps), "--", color=line.get_color(),
                       label=f"{label}, комплексное время")
    decay.set_ylabel(r"Показатель затухания $\alpha$")
    scaled.set_ylabel(r"$\alpha/\sqrt{\delta}$")
    for axis in (decay, scaled):
        axis.set_xlabel(r"Превышение порога $\delta$, %")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=9)
    figure.savefig(output, dpi=170)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b", type=float, default=300)
    parser.add_argument("--c", type=float, default=100)
    parser.add_argument("--gaps", type=float, nargs="+", default=GAPS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not isfinite(args.b) or args.b <= 0 or not isfinite(args.c):
        parser.error("Use finite harmonics with b > 0")
    gaps = tuple(sorted(set(args.gaps), reverse=True))
    if len(gaps) < 2 or not all(1e-8 <= gap <= 0.1 for gap in gaps):
        parser.error("Use at least two distinct relative gaps between 1e-8 and 0.1")
    series = {"Адлер": report(Case.from_harmonics(args.b, 0), gaps, "Adler")}
    if args.c != 0:
        series["Бигармонический случай"] = report(
            Case.from_harmonics(args.b, args.c), gaps, "Biharmonic",
        )
    if args.output:
        plot(series, args.output)


if __name__ == "__main__":
    main()
