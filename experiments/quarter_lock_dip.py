"""Resolve the linear opening minimum of the 1/4 synchronization tongue."""

import csv
from fractions import Fraction
from functools import lru_cache
from math import tau

from matplotlib.figure import Figure
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq

from experiments.subharmonic_opening import DRIVE, OUTPUT, PERIOD, edges
from operators.fourier_flow import FourierFlow


LOCK = Fraction(1, 4)
quadrature = lru_cache(maxsize=2)(leggauss)


def compensation(first, phases, quadrature_order=32, *, drive=DRIVE, period=PERIOD, split=False):
    def half_flows(detuning):
        return [FourierFlow(tau * drift, tau * first, phase_tolerance=2e-14,
                            allow_integral_fallback=False)
                for drift in (detuning + drive, detuning - drive)]

    def residual(detuning):
        flows = half_flows(detuning)
        phase = 0.0
        for flow in flows * 4:
            phase = flow.step(phase, period / 2)
        return phase - tau

    center = float(LOCK) / period
    span = 12 * PERIOD / period
    detuning = brentq(residual, center - span, center + span, xtol=5e-13)
    nodes, weights = quadrature(quadrature_order)
    phase = phases.copy()
    d_detuning = np.zeros_like(phases)
    d_second = np.zeros((2, len(phases)))

    halves = list(zip((detuning + drive, detuning - drive), half_flows(detuning), strict=True))
    for index, (drift, flow) in enumerate(halves * LOCK.denominator):
        end = np.array([flow.step(x, period / 2) for x in phase])
        velocity_in = drift - first * np.sin(phase)
        velocity_out = drift - first * np.sin(end)
        turns = np.trunc((end - phase) / tau)
        distance = end - phase - turns * tau

        def integrals(start, length):
            x = start[..., None] + length[..., None] * (1 + nodes) / 2
            reciprocal_square = 1 / (drift - first * np.sin(x))**2
            return (length / 2 * (reciprocal_square @ weights),
                    length / 2 * ((-np.sin(2 * x) * reciprocal_square) @ weights))

        turn_detuning, turn_second = integrals(np.array(0.0), np.array(tau))
        partial_detuning, partial_second = integrals(phase, distance)
        # Implicit differentiation of the half-period travel-time integral.
        d_detuning = velocity_out * (d_detuning / velocity_in + turns * turn_detuning + partial_detuning)
        d_second *= velocity_out / velocity_in
        d_second[index % 2] += velocity_out * (turns * turn_second + partial_second)
        phase = end
    assert np.max(np.abs(phase - phases - tau)) < 1e-11
    assert np.all(d_detuning > 0)
    contributions = -d_second / d_detuning
    return contributions if split else contributions.sum(axis=0)


def main():
    OUTPUT.mkdir(exist_ok=True)
    phases = tau * np.arange(512) / 512

    def fourth(values):
        return 2 * np.mean(values * np.exp(-4j * phases))

    # The leading coefficient reverses sign across the narrow minimum.
    minimum = brentq(lambda first: fourth(compensation(first, phases)).real,
                     355, 358, xtol=1e-7)
    at_minimum = compensation(minimum, phases)
    discrepancy = np.max(np.abs(at_minimum - compensation(minimum, phases, 64)))
    assert discrepancy < 1e-13, discrepancy
    amplitudes = sorted({*np.linspace(320, 400, 81),
                         *np.linspace(minimum - 0.5, minimum + 0.5, 21), minimum})
    sweep = []
    for first in amplitudes:
        values = compensation(first, phases)
        coefficient = fourth(values)
        sweep.append((first, float(np.ptp(values)), coefficient.real, coefficient.imag))

    figure = Figure(figsize=(11, 8), layout="constrained")
    (dip, profiles), (spectra, widths) = figure.subplots(2, 2)
    x, y, _, _ = np.array(sweep).T
    dip.semilogy(x, y, color="#245583")
    dip.axvline(minimum, color="#777777", ls="--")
    dip.set(title=rf"Линейный коэффициент · минимум около {minimum:.4f} Гц",
            xlabel=r"$\Omega_1/(2\pi)$, Гц", ylabel=r"$C_{1/4}$")
    for first, color in zip((340, minimum, 380), ("#245583", "#087b67", "#a74330"), strict=True):
        values = compensation(first, phases)
        label = f"{first:.4f}".rstrip("0").rstrip(".") + " Гц"
        profiles.plot(np.append(phases, tau), np.append(values, values[0]), color=color, label=label)
        amplitudes = 2 * np.abs(np.fft.rfft(values) / len(values))
        spectra.semilogy(np.arange(1, 17), amplitudes[1:17], "o-", color=color, ms=3, label=label)
    profiles.set(title="Фазовые профили", xlim=(0, tau), xlabel=r"$\varphi$, рад", ylabel=r"$h(\varphi)$")
    profiles.set_xticks(np.linspace(0, tau, 5), ("0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"))
    profiles.legend()
    spectra.axhline(max(2 * discrepancy, 1e-16), color="#777777", ls="--",
                   label="Разрешение у минимума")
    spectra.set(title="Амплитудные спектры", xlabel="Номер гармоники", ylabel=r"$2|\widehat h_n|$")
    spectra.set_xticks((1, 4, 8, 12, 16))
    spectra.legend(fontsize=8)

    measurements = []
    for second in (0, 0.3, 0.5, 1, 2, 3, 5, 7, 10, 15, 20):
        fine = edges(LOCK, second, 128, 5e-12, first=minimum)
        coarse = edges(LOCK, second, 64, 2e-11, phase_tolerance=1e-12, first=minimum)
        discrepancy_hz = float(np.abs(fine - coarse).sum())
        width = float(fine[1] - fine[0])
        resolved = width > max(1e-10, 10 * discrepancy_hz)
        measurements.append((second, *fine, width, discrepancy_hz, resolved))
    data = np.array([(second, width) for second, _, _, width, _, resolved in measurements if resolved])
    widths.loglog(*data.T, "o-", color="#245583", label="Разрешённые ширины")
    fit_x, fit_y = data[:5].T
    exponent, intercept = np.polyfit(np.log(fit_x), np.log(fit_y), 1)
    widths.loglog(fit_x, np.exp(intercept) * fit_x**exponent, "--", color="#a74330",
                  label=f"Наклон {exponent:.2f}")
    widths.set(title="Прямое измерение в минимуме", xlabel=r"$\Omega_2/(2\pi)$, Гц",
               ylabel=r"$\Delta\Omega_{1/4}/(2\pi)$, Гц")
    widths.legend()
    for axis in figure.axes:
        axis.grid(alpha=0.25)
    figure.savefig(OUTPUT / "quarter_lock_dip.png", dpi=180)
    for filename, header, rows in (
        ("quarter_lock_dip.csv", ("omega1_hz", "C", "fourth_real", "fourth_imag"), sweep),
        ("quarter_lock_dip_widths.csv", ("omega2_hz", "lower_hz", "upper_hz", "width_hz",
                                        "edge_discrepancy_hz", "resolved"), measurements),
    ):
        with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
    print(f"omega1={minimum:.9f} Hz, C={np.ptp(at_minimum):.6g}, "
          f"quadrature discrepancy={discrepancy:.3g}, width slope={exponent:.5f} "
          f"on {fit_x[0]:g}–{fit_x[-1]:g} Hz")


if __name__ == "__main__":
    main()
