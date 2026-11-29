"""Sweep the linear opening coefficient over the first-harmonic amplitude."""

import csv

from matplotlib.figure import Figure
import numpy as np

from experiments.subharmonic_opening import LOCKS, OUTPUT, compensation_curve, edges


AMPLITUDES = (0, 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 300, 320, 340, 360, 380, 400)


def main():
    OUTPUT.mkdir(exist_ok=True)
    figure = Figure(figsize=(9, 5), layout="constrained")
    axis = figure.subplots()
    samples, fits = [], []
    for lock in LOCKS:
        resolved_points = []
        for first in AMPLITUDES:
            _, values, _, _, resonance, discrepancy, _ = compensation_curve(lock, first)
            coefficient = float(np.ptp(values))
            resolved = coefficient > max(1e-10, 20 * discrepancy)
            direct = ""
            if first == 128:
                lower, upper = edges(lock, 1, 128, 5e-12, first=first)
                direct = upper - lower
                assert abs(direct / coefficient - 1) < 0.01, (lock, coefficient, direct)
            samples.append((lock, first, resonance, coefficient, discrepancy, resolved, direct))
            if first == 0:
                assert resolved == (lock.denominator == 2), (lock, coefficient)
            elif resolved:
                resolved_points.append((first, coefficient))

        x, y = np.array(resolved_points).T
        fit_x, fit_y = x[:4], y[:4]
        assert len(fit_x) == 4, (lock, fit_x)
        exponent, log_prefactor = np.polyfit(np.log(fit_x), np.log(fit_y), 1)
        shorter, _ = np.polyfit(np.log(fit_x[:-1]), np.log(fit_y[:-1]), 1)
        prefactor = np.exp(log_prefactor)
        fits.append((lock, fit_x[0], fit_x[-1], exponent, shorter, prefactor))
        line, = axis.loglog(x, y, "o-", lw=1.2, ms=4, label=str(lock))
        axis.loglog(fit_x, prefactor * fit_x**exponent, "--", color=line.get_color(), lw=2)
        print(f"{lock}: m={exponent:.6f} ({shorter:.6f} on first three), "
              f"K={prefactor:.6g}, fit {fit_x[0]:g}–{fit_x[-1]:g} Hz", flush=True)

    axis.set(
        xlabel=r"Первая гармоника $\Omega_1/(2\pi)$, Гц",
        ylabel=r"$C_{p/q}=\max h-\min h$",
        title="Линейный коэффициент раскрытия при изменении первой гармоники",
    )
    axis.legend(title=r"$\rho=p/q$")
    axis.grid(which="both", alpha=0.2)
    figure.savefig(OUTPUT / "first_harmonic_scaling.png", dpi=180)
    for filename, header, rows in (
        ("first_harmonic_scaling.csv", ("rho", "omega1_hz", "resonance_hz", "C",
                                       "refinement_discrepancy", "resolved", "width_at_omega2_1_hz"), samples),
        ("first_harmonic_fits.csv", ("rho", "min_omega1_hz", "max_omega1_hz", "m",
                                    "m_without_largest", "K_using_Hz"), fits),
    ):
        with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
