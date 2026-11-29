"""Trace local lines of suppressed linear opening for the 1/4 tongue."""

import csv
from math import sqrt, tau

from matplotlib.figure import Figure
import numpy as np
from scipy.optimize import brentq

from experiments.quarter_lock_dip import OUTPUT, compensation


DRIVES = (3000, 4500, 6000, 9000, 12000, 30000, 60000)
OFFSETS = (-8, -4, -1, 0, 1, 4, 8)


def find_suppression(drive):
    phases = tau * np.arange(128) / 128
    projection = 2 * np.cos(4 * phases) / len(phases)
    grid = np.linspace(100, 650, 23) * sqrt(drive / 6000)

    def cosine_component(first):
        return float(compensation(first, phases, drive=drive) @ projection)

    previous = cosine_component(grid[0])
    for left, right in zip(grid[:-1], grid[1:]):
        current = cosine_component(right)
        if previous * current <= 0:
            first = brentq(cosine_component, left, right, xtol=1e-6)
            fine_phases = tau * np.arange(512) / 512
            profile = compensation(first, fine_phases, drive=drive)
            refined = compensation(first, fine_phases, 64, drive=drive)
            difference = float(np.max(np.abs(profile - refined)))
            span = float(np.ptp(refined))
            if span <= max(2e-14, 10 * difference):
                return first, span, difference
        previous = current
    return None


def main():
    OUTPUT.mkdir(exist_ok=True)
    figure = Figure(figsize=(10, 4.8), layout="constrained")
    overview, branches = figure.subplots(1, 2)
    rows, central = [], []
    for nominal in DRIVES:
        local = []
        for offset in OFFSETS:
            drive = nominal + offset
            result = find_suppression(drive)
            if result is None:
                rows.append((nominal, offset, drive, "", "", "", ""))
                continue
            first, span, difference = result
            effective = sqrt((drive - first) * (drive + first))
            rows.append((nominal, offset, drive, first, span, difference, effective))
            local.append((offset, first**2 / (2 * drive)))
            if offset == 0:
                central.append((drive, first))
                print(f"{drive:g} Hz: critical first={first:.6f} Hz, span={span:.3g}, "
                      f"quadrature difference={difference:.3g}", flush=True)
        if local:
            branches.plot(*np.array(local).T, "o-", ms=3, label=f"{nominal / 1000:g}")

    for drive in (5750, 6250):
        result = find_suppression(drive)
        if result is None:
            rows.append(("", "", drive, "", "", "", ""))
        else:
            first, span, difference = result
            rows.append(("", "", drive, first, span, difference, sqrt((drive - first) * (drive + first))))
        print(f"Control at {drive:g} Hz: {result}", flush=True)

    assert len(central) == len(DRIVES), central
    assert abs(dict(central)[6000] - 356.5757) < 0.001
    drives, y = np.array(central).T
    x = drives / 1000
    overview.loglog(x, y, "o", color="#245583", label="Найденные точки")
    overview.loglog(x, y[-1] * np.sqrt(x / x[-1]), "--", color="#777777",
                    label=r"Ориентир $\propto\sqrt{f_B}$")
    overview.set(title="Семь заданных амплитуд", xlabel=r"$f_B=\Omega_B/(2\pi)$, кГц",
                 ylabel=r"Критическая $f_1=\Omega_1/(2\pi)$, Гц")
    overview.set_xticks((3, 6, 12, 30, 60), ("3", "6", "12", "30", "60"))
    overview.tick_params(axis="x", which="minor", labelbottom=False)
    branches.set(title="Локальные линии подавления",
                 xlabel=r"Сдвиг подстановки $f_B-f_{B,0}$, Гц",
                 ylabel=r"$f_1^2/(2f_B)$, Гц")
    overview.legend()
    branches.legend(title=r"$f_{B,0}$, кГц", ncols=2)
    for axis in (overview, branches):
        axis.grid(alpha=0.25)
    figure.savefig(OUTPUT / "quarter_lock_critical_drive.png", dpi=180)

    with (OUTPUT / "quarter_lock_critical_drive.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("nominal_drive_hz", "offset_hz", "drive_hz", "critical_first_hz",
                         "residual_span", "quadrature_discrepancy", "effective_drive_hz"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
