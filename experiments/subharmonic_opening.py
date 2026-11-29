"""Measure subharmonic opening under square-wave drive and plot rotation staircases."""

import csv
from fractions import Fraction
from math import tau
from pathlib import Path

from matplotlib.figure import Figure
import numpy as np
from scipy.optimize import brentq

from analysis.locking_edges import locking_edges
from analysis.rotation_number import rotation_number
from models.biharmonic import BiharmonicModel
from operators.fourier_flow import square_wave_map
from operators.integral_flow import square_wave_map as integral_map


PERIOD = 0.004
DRIVE = 6000
FIRST = 300
AMPLITUDES = (0, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)
LOCKS = tuple(map(Fraction, ("1/4", "1/3", "1/2", "2/3", "3/4")))
OUTPUT = Path("subharmonic_opening")


def make_map(detuning, amplitude, phase_tolerance=2e-13, *, first=FIRST, integral=False):
    model = BiharmonicModel(tau * detuning, tau * DRIVE, tau * first, PERIOD, tau * amplitude)
    args = model.drifts, model.omega_l, model.omega_2, model.period
    if integral:
        return integral_map(*args)
    return square_wave_map(*args, phase_tolerance=phase_tolerance, allow_integral_fallback=False)


def edges(lock, amplitude, samples, edge_tolerance, **kwargs):
    left, right = locking_edges(
        lambda detuning: make_map(detuning, amplitude, **kwargs),
        lock, PERIOD, 12, samples, edge_tolerance,
    )
    if left is None or right is None:
        raise RuntimeError(f"No bracket for rho={lock}, second harmonic={amplitude} Hz")
    return np.array([left, right])


def plot_staircases(rows):
    figure = Figure(figsize=(10, 7), layout="constrained")
    overview, zoom = figure.subplots(2, 1)
    figure.suptitle(r"Число вращения при $\Omega_1/(2\pi)=300$ Гц, $T=4$ мс")
    for amplitude, color in zip((0, 10, 30, 100), ("#333333", "#2673ae", "#00836a", "#c24a33")):
        plateaus = {
            lock: (left, right) for lock, second, left, right, _, _, resolved in rows
            if second == amplitude and resolved
        }
        for axis, limits, periods in ((overview, (-25, 275), 400), (zoom, (122.5, 126.8), 1600)):
            detunings = np.linspace(*limits, 161)
            for left, right in plateaus.values():
                if limits[0] <= left <= right <= limits[1]:
                    detunings = np.union1d(detunings, [left, right])
            rotations = []
            for detuning in detunings:
                plateau = next((lock for lock, (left, right) in plateaus.items()
                                if left <= detuning <= right), None)
                if plateau is None:
                    rotations.append(rotation_number(make_map(detuning, amplitude), periods).rho)
                else:
                    rotations.append(float(plateau))
            offset = 0.5 if axis is zoom else 0
            axis.plot(detunings, np.array(rotations) - offset, color=color,
                      label=f"{amplitude:g} Гц")
            if axis is zoom and Fraction(1, 2) in plateaus:
                axis.hlines(0, *plateaus[Fraction(1, 2)], color=color, lw=4, alpha=0.65)
    overview.legend(title=r"$\Omega_2/(2\pi)$", ncols=4)
    overview.set(ylabel=r"$\rho$, обороты за период")
    zoom.set(ylabel=r"$\rho-1/2$", title=r"Окрестность зоны $\rho=1/2$")
    for axis in (overview, zoom):
        axis.set_xlabel(r"Расстройка $\Omega/(2\pi)$, Гц")
        axis.grid(alpha=0.2)
    figure.savefig(OUTPUT / "staircases.png", dpi=180)


def compensation_curve(lock, first=FIRST):
    """Linearize the lifted q-period return at the unperturbed p/q resonance."""
    def displacement(advance, phase):
        end = phase
        for _ in range(lock.denominator):
            end = advance(end)
        return end - phase - lock.numerator * tau

    center = float(lock) / PERIOD
    detuning = brentq(
        lambda value: displacement(make_map(value, 0, first=first), 0),
        center - 12, center + 12, xtol=5e-12,
    )
    unperturbed = make_map(detuning, 0, first=first)

    def central_derivatives(phases, step):
        derivatives = []
        for d_omega, d_second in ((step, 0), (0, step)):
            plus = make_map(detuning + d_omega, d_second, first=first)
            minus = make_map(detuning - d_omega, -d_second, first=first)
            derivatives.append(np.array([
                (displacement(plus, phase) - displacement(minus, phase)) / (2 * step)
                for phase in phases
            ]))
        return np.array(derivatives)

    results = []
    for step, count in ((0.2, 512), (0.1, 1024)):
        phases = np.linspace(0, tau, count, endpoint=False)
        assert max(abs(displacement(unperturbed, phase)) for phase in phases) < 1e-11
        # Richardson extrapolation cancels the leading central-difference error.
        slopes = (4 * central_derivatives(phases, step / 2) - central_derivatives(phases, step)) / 3
        d_detuning, d_second = slopes
        assert np.all(d_detuning > 0)
        values = -d_second / d_detuning
        before, after = np.roll(values, 1), np.roll(values, -1)
        maxima = (values > before) & (values > after)
        minima = (values < before) & (values < after)
        results.append((float(np.ptp(values)), int(maxima.sum()), int(minima.sum())))
    coarse, fine = results
    difference = abs(fine[0] - coarse[0])
    return phases, values, maxima, minima, detuning, difference, coarse[1:] == fine[1:]


def draw_compensation(axis, lock):
    phases, values, maxima, minima, detuning, difference, stable_count = compensation_curve(lock)
    if difference > 1e-3 * np.ptp(values) or not stable_count:
        print(f"{lock}: compensation extrema did not stabilize under refinement", flush=True)
    print(
        f"{lock}: resonance={detuning:.12f} Hz, span={np.ptp(values):.9g}, "
        f"maxima={maxima.sum()}, minima={minima.sum()}, refinement difference={difference:.3g}",
        flush=True,
    )
    axis.plot(np.append(phases, tau), np.append(values, values[0]), color="#245583", lw=2)
    axis.scatter(phases[maxima], values[maxima], color="#a74330", s=18, zorder=3)
    axis.scatter(phases[minima], values[minima], color="#087b67", s=18, zorder=3)
    axis.axhline(values.min(), color="#666666", ls="--", lw=1)
    axis.axhline(values.max(), color="#666666", ls="--", lw=1)
    axis.set(
        xlim=(0, tau), xlabel=r"Начальная фаза $\varphi$, рад",
        ylabel=r"$h(\varphi)$",
        title=rf"$\rho={lock}$ · размах {np.ptp(values):.6g}",
    )
    axis.set_xticks(np.linspace(0, tau, 5), ("0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"))
    axis.grid(alpha=0.2)


def plot_compensation_curves():
    figure = Figure(figsize=(8, 4.5), layout="constrained")
    draw_compensation(figure.subplots(), Fraction(1, 2))
    figure.savefig(OUTPUT / "half_lock_compensation.png", dpi=180)

    figure = Figure(figsize=(10, 7), layout="constrained")
    figure.suptitle("Коэффициент компенсации расстройки")
    other_locks = [lock for lock in LOCKS if lock != Fraction(1, 2)]
    for axis, lock in zip(figure.subplots(2, 2).flat, other_locks, strict=True):
        draw_compensation(axis, lock)
    figure.savefig(OUTPUT / "subharmonic_compensation.png", dpi=180)


def main():
    OUTPUT.mkdir(exist_ok=True)
    plot_compensation_curves()
    rows = []
    for lock in LOCKS:
        for amplitude in AMPLITUDES:
            coarse = edges(lock, amplitude, 64, 1e-10, phase_tolerance=1e-12)
            fine = edges(lock, amplitude, 128, 5e-12)
            error = float(np.abs(fine - coarse).sum())
            if amplitude == 1:
                reference = edges(lock, amplitude, 64, 5e-12, integral=True)
                error = max(error, float(np.abs(fine - reference).sum()))
                print(f"{lock}: integral cross-check, total edge difference {error:.3g} Hz", flush=True)
            width = fine[1] - fine[0]
            resolved = width > max(1e-9, 10 * error)
            rows.append((lock, amplitude, *fine, width, error, resolved))
            if amplitude == 0:
                assert abs(width) <= max(1e-9, 10 * error), (lock, width)

    with (OUTPUT / "widths.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("rho", "omega2_hz", "lower_hz", "upper_hz", "width_hz",
                         "edge_discrepancy_hz", "resolved"))
        writer.writerows(rows)

    figure = Figure(figsize=(8, 5), layout="constrained")
    axis = figure.subplots()
    with (OUTPUT / "fits.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("rho", "min_omega2_hz", "max_omega2_hz", "k", "k_without_largest",
                         "C_using_Hz"))
        for lock in LOCKS:
            x, y = np.array([
                (amplitude, width) for ratio, amplitude, _, _, width, _, resolved in rows
                if ratio == lock and amplitude > 0 and resolved
            ]).T
            line, = axis.loglog(x, y, "o-", label=str(lock), ms=4, lw=1)
            fit_x, fit_y = x[:4], y[:4]
            assert len(fit_x) == 4, (lock, fit_x)
            k, log_c = np.polyfit(np.log(fit_x), np.log(fit_y), 1)
            k_short, _ = np.polyfit(np.log(fit_x[:-1]), np.log(fit_y[:-1]), 1)
            c = np.exp(log_c)
            writer.writerow((lock, fit_x[0], fit_x[-1], k, k_short, c))
            axis.loglog(fit_x, c * fit_x**k, "--", color=line.get_color(), lw=2)
            print(f"{lock}: k={k:.6f}, C={c:.6g}, fit {fit_x[0]:g}–{fit_x[-1]:g} Hz", flush=True)
    axis.set(xlabel=r"$\Omega_2/(2\pi)$, Гц", ylabel=r"$\Delta\Omega_{p/q}/(2\pi)$, Гц",
             title="Раскрытие субгармонических зон")
    axis.legend(title=r"$\rho=p/q$")
    axis.grid(which="both", alpha=0.2)
    figure.savefig(OUTPUT / "widths.png", dpi=180)
    plot_staircases(rows)


if __name__ == "__main__":
    main()
