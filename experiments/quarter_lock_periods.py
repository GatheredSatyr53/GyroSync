"""Compare scaled period maps and check the outer suppression branches."""

import csv
from math import tau

from matplotlib.figure import Figure
import numpy as np

from experiments.quarter_lock_dip import OUTPUT, PERIOD, compensation


def outer_branch(integer, side, y):
    """Predict x where one half-flow makes k turns and the other differs by 1/4."""
    other = integer + side / 4
    mean_square = (integer**2 + other**2) / 2
    difference = (other**2 - integer**2) / 4
    total = mean_square + y**2
    drive_square = (total + np.sqrt(total**2 - 4 * difference**2)) / 2
    return np.sqrt(drive_square - y**2)


def main():
    with (OUTPUT / "quarter_lock_map.csv").open(encoding="utf-8", newline="") as file:
        raster = np.array([(float(r["drive_hz"]), float(r["first_hz"]), float(r["C"]))
                           for r in csv.DictReader(file)])
    drives = np.unique(raster[:, 0])
    firsts = np.unique(raster[:, 1])
    drive, first, coefficients = raster.T.reshape((3, len(firsts), len(drives)))
    x = PERIOD / 2 * np.sqrt(drive**2 - first**2)
    y = PERIOD / 2 * first
    with (OUTPUT / "quarter_lock_map_minima.csv").open(encoding="utf-8", newline="") as file:
        minima = np.array([(float(r["effective_drive_hz"]) * PERIOD / 2,
                            float(r["first_hz"]) * PERIOD / 2)
                           for r in csv.DictReader(file) if r["strong_suppression"] == "True"])
    minima_x, minima_y = minima.T
    side = np.sign(minima_x - np.rint(minima_x))
    integer = np.rint(minima_x)
    outer = np.abs(np.abs(minima_x - integer) - 0.125) < 0.005
    predicted = outer_branch(integer[outer], side[outer], minima_y[outer])
    error = float(np.max(np.abs(predicted - minima_x[outer])))
    assert error < 1e-6, error

    figure = Figure(figsize=(12, 4.7), layout="constrained")
    axes = figure.subplots(1, 3, sharex=True, sharey=True)
    phases = tau * np.arange(128) / 128
    checks = []
    for axis, period in zip(axes, (0.002, PERIOD, 0.008), strict=True):
        scale = PERIOD / period
        mesh = axis.pcolormesh(x, y, np.log10(np.maximum(coefficients, 1e-10)),
                               shading="nearest", vmin=-10, cmap="viridis")
        axis.scatter(minima_x, minima_y, s=4, color="#ff785e", label="Численные минимумы")
        for k, direction in ((11, -1), (11, 1), (12, -1), (12, 1), (13, -1)):
            axis.plot(outer_branch(k, direction, y[:, 0]), y[:, 0], "--", color="white", lw=0.9,
                      label="Критерий целого оборота" if (k, direction) == (11, -1) else None)
        axis.set(title=f"{period * 1000:g} мс · {drives[0] * scale / 1000:g}–"
                       f"{drives[-1] * scale / 1000:g} кГц",
                 xlim=(10.58, 13.01), ylim=(0, 3), xlabel=r"$x$")
        for nominal_drive, nominal_first in ((5520, 1400), (5750, 800), (6000, 356.575687),
                                             (6200, 1000), (6500, 1500)):
            reference = np.ptp(compensation(nominal_first, phases, drive=nominal_drive))
            measured = np.ptp(compensation(nominal_first * scale, phases,
                                          drive=nominal_drive * scale, period=period))
            checks.append((period * 1000, nominal_drive * scale, nominal_first * scale,
                           reference, measured, abs(reference - measured)))
    axes[0].set_ylabel(r"$y$")
    axes[0].legend(loc="upper left", fontsize=8, facecolor="#222222", labelcolor="white")
    figure.colorbar(mesh, ax=axes, label=r"$\log_{10} C_{1/4}$", extend="min")
    figure.suptitle("Зона 1/4 в безразмерных координатах")
    figure.savefig(OUTPUT / "quarter_lock_periods.png", dpi=180)

    with (OUTPUT / "quarter_lock_period_checks.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("period_ms", "drive_hz", "first_hz", "reference_C", "recomputed_C", "absolute_difference"))
        writer.writerows(checks)
    deviation = max(row[-1] for row in checks)
    assert deviation < 1e-12, deviation
    print(f"Scaling check: max |delta C|={deviation:.3g}; outer points={outer.sum()}, "
          f"max |delta x|={error:.3g}", flush=True)
    for k in (11, 12, 13):
        offsets = minima_x[(integer == k) & ~outer] - k
        for direction in (-1, 1):
            selected = offsets[direction * offsets > 0]
            if len(selected):
                print(f"k={k}, side={direction:+d}: inner offset {selected.min():.6f}…{selected.max():.6f}")


if __name__ == "__main__":
    main()
