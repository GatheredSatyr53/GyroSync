"""Map the 1/4 linear opening and refine narrow minima between grid points."""

import csv
from math import tau

from matplotlib.figure import Figure
import numpy as np
from scipy.optimize import minimize_scalar

from experiments.quarter_lock_dip import OUTPUT, compensation


DRIVES = np.linspace(5500, 6500, 101)
FIRSTS = np.linspace(0, 1500, 101)
MAP_PHASES = tau * np.arange(32) / 32
FINE_PHASES = tau * np.arange(256) / 256


def coefficient(drive, first, phases, order=32):
    return float(np.ptp(compensation(first, phases, order, drive=drive)))


def main():
    OUTPUT.mkdir(exist_ok=True)
    raster = np.zeros((len(FIRSTS), len(DRIVES)))
    minima = []
    for row, first in enumerate(FIRSTS[1:], start=1):
        values = np.array([coefficient(drive, first, MAP_PHASES) for drive in DRIVES])
        raster[row] = values
        if row % 3 == 1:
            outside = np.pad(values, 1, constant_values=np.inf)
            indices = np.flatnonzero((values < outside[:-2]) & (values < outside[2:]))
            for index in indices:
                center = DRIVES[index]
                result = minimize_scalar(
                    lambda offset: coefficient(center + offset, first, FINE_PHASES),
                    bounds=(max(DRIVES[0] - center, -10), min(DRIVES[-1] - center, 10)),
                    method="bounded", options={"xatol": 1e-9},
                )
                assert result.success
                drive = center + result.x
                refined = coefficient(drive, first, FINE_PHASES, 64)
                effective = np.sqrt((drive - first) * (drive + first))
                minima.append((drive, first, effective, refined, abs(refined - result.fun),
                               values[index], refined < 1e-9 and refined < values[index] / 100))
        if row % 20 == 0:
            print(f"Map rows: {row}/{len(FIRSTS) - 1}", flush=True)

    with (OUTPUT / "quarter_lock_critical_drive.csv").open(encoding="utf-8", newline="") as file:
        anchors = [(float(row["drive_hz"]), float(row["critical_first_hz"]), float(row["effective_drive_hz"]))
                   for row in csv.DictReader(file)
                   if row["nominal_drive_hz"] == "6000" and row["critical_first_hz"]]
    assert len(anchors) == 7
    with (OUTPUT / "quarter_lock_map.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("drive_hz", "first_hz", "C"))
        for first, values in zip(FIRSTS, raster, strict=True):
            writer.writerows(zip(DRIVES, np.full_like(DRIVES, first), values, strict=True))
    with (OUTPUT / "quarter_lock_map_minima.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("drive_hz", "first_hz", "effective_drive_hz", "C",
                         "quadrature_discrepancy", "nearest_grid_C", "strong_suppression"))
        writer.writerows(minima)

    figure = Figure(figsize=(10, 6.5), layout="constrained")
    axis = figure.subplots()
    image = axis.pcolormesh(DRIVES, FIRSTS, np.log10(np.maximum(raster, 1e-10)),
                            shading="nearest", cmap="viridis", vmin=-10)
    figure.colorbar(image, ax=axis, label=r"$\log_{10} C_{1/4}$", extend="min")
    for index, (_, _, effective) in enumerate(anchors):
        axis.plot(np.hypot(effective, FIRSTS), FIRSTS, "--", color="white", alpha=0.65, lw=0.9,
                  label=r"$\sqrt{f_B^2-f_1^2}=\mathrm{const}$ через прежние точки" if index == 0 else None)
    axis.scatter(*np.array([(drive, first) for drive, first, _ in anchors]).T,
                 facecolors="none", edgecolors="white", s=32, label="Прежние точки")
    strong = [(drive, first) for drive, first, _, _, _, _, suppressed in minima if suppressed]
    assert strong
    axis.scatter(*np.array(strong).T, color="#ff785e", s=12, label="Уточнённые глубокие минимумы")
    axis.set(xlim=(5500, 6500), ylim=(0, 1500), xlabel=r"Подстановка $f_B$, Гц",
             ylabel=r"Первая гармоника $f_1$, Гц", title=r"Карта линейного раскрытия зоны $1/4$ · $T=4$ мс")
    axis.legend(loc="upper left", facecolor="#222222", labelcolor="white", framealpha=0.8)
    figure.savefig(OUTPUT / "quarter_lock_map.png", dpi=180)
    print(f"Refined minima: {len(minima)}, strong suppression: {len(strong)}", flush=True)


if __name__ == "__main__":
    main()
