"""Separate the two half-period contributions to the opening of the 1/4 tongue."""

import csv
from math import tau

from matplotlib.figure import Figure
import numpy as np

from experiments.quarter_lock_critical_drive import find_suppression
from experiments.quarter_lock_dip import DRIVE, OUTPUT, PERIOD, compensation
from experiments.quarter_lock_periods import outer_branch


def main():
    result = find_suppression(DRIVE)
    assert result is not None
    first = result[0]
    y = PERIOD / 2 * first
    outer_drive = 2 / PERIOD * np.hypot(outer_branch(12, 1, y), y)
    phases = np.linspace(0, tau, 513)
    figure = Figure(figsize=(12, 4.5), layout="constrained")
    ordinary, outer, inner = figure.subplots(1, 3, sharex=True)
    figure.suptitle(rf"Зона $1/4$ · вклады полупериодов при $f_1={first:.4f}$ Гц")
    cases = ((ordinary, "Обычная точка", 6100), (outer, "Крайняя ветвь", outer_drive),
             (inner, "Внутренняя ветвь", DRIVE))
    rows, spans = [], []
    for axis, label, drive in cases:
        plus, minus = compensation(first, phases, 64, drive=drive, split=True)
        total = plus + minus
        coarse = compensation(first, phases, drive=drive, split=True)
        assert np.max(np.abs(coarse - np.array([plus, minus]))) < 1e-13
        measured = tuple(float(np.ptp(values)) for values in (plus, minus, total))
        spans.append(measured)
        rows.extend((label, drive, first, *row) for row in zip(phases, plus, minus, total, strict=True))
        for values, color, style, name in (
            (plus, "#245583", "-", r"$h_+$"),
            (minus, "#a74330", "-", r"$h_-$"),
            (total, "#282828", "--", r"$h_++h_-$"),
        ):
            axis.plot(phases, values, style, color=color, lw=1.6, label=name)
        axis.set(title=f"{label}\n$f_B={drive:.4f}$ Гц", xlabel=r"$\varphi$, рад",
                 xlim=(0, tau))
        axis.set_xticks(np.linspace(0, tau, 5), ("0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"))
        axis.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
        axis.grid(alpha=0.2)
        print(f"{label}, {drive:.6f} Hz: spans {measured[0]:.8g}, {measured[1]:.8g}, "
              f"{measured[2]:.8g}", flush=True)
    assert min(spans[0]) > 1e-8
    assert max(spans[1]) < 1e-13
    assert min(spans[2][:2]) > 1e-8 and spans[2][2] < 1e-13
    outer.set_ylim(inner.get_ylim())
    ordinary.set_ylabel(r"$h(\varphi)$")
    handles, labels = ordinary.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    OUTPUT.mkdir(exist_ok=True)
    figure.savefig(OUTPUT / "quarter_lock_half_periods.png", dpi=180)
    with (OUTPUT / "quarter_lock_half_periods.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("case", "drive_hz", "first_hz", "phase_rad", "h_plus", "h_minus", "h_total"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
