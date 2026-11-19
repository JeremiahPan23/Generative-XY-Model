"""Replot ten saved L4 efficiency points in ascending physical temperature.

Run with the project Python environment from any working directory:
    python path/to/plot_l4_efficiency_ascending.py

The input is the verified public table, checked against the original table when
that local archive is present. Two low-temperature insets retain the same measured
points. Acceptance uses 3580 retained attempts; importance ESS/n uses 4096 paths.
The figure and this script are the only output artifacts.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "publication/results/multitemperature_efficiency.csv"
SOURCE_SHA256 = "e7dbe6b0d5d5084b843e40c2931e7cf0687a647d28389aaf598f7bd660a69992"
ARCHIVE = ROOT / "results/sps_intermediate/efficiency_28965/comparison/curves.csv"
OUTPUT = Path(__file__).resolve().parents[1] / "figures/l4_efficiency_ascending.pdf"
FIELDS = ("temperature", "time", "accepted_fraction", "importance_ess_fraction")
STYLES = (("free", "#6F59A5", "s", "--", "Free"),
          ("nelson", "#118766", "o", "-", "Nelson"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {(row["arm"], float(row["temperature"])):
                tuple(float(row[field]) for field in FIELDS)
                for row in csv.DictReader(handle)}


def main():
    source_bytes = SOURCE.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError("The verified public efficiency table has changed")
    rows = read_rows(SOURCE)
    if len(rows) != 24 or {key[0] for key in rows} != {"free", "nelson"}:
        raise ValueError("Expected both arms at all twelve measured temperatures")
    archive_check = "unavailable"
    if ARCHIVE.exists():
        if read_rows(ARCHIVE) != rows:
            raise ValueError("Public values differ from the original archived table")
        archive_check = "all 24 arm/temperature records identical"
    temperatures = sorted(temperature for arm, temperature in rows if arm == "nelson" and temperature <= 2)
    if len(temperatures) != 10 or temperatures[0] != 0.87 or temperatures[-1] != 2:
        raise ValueError("Expected the ten measured temperatures from 0.87 to 2")
    temperature = np.array(temperatures)
    zoom = temperature <= 1.0
    values = {arm: np.array([rows[(arm, value)] for value in temperatures])
              for arm in ("free", "nelson")}
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif", "font.size": 8,
        "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "pdf.fonttype": 42,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.65, "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
    })
    figure, axes = plt.subplots(1, 2, figsize=(159 / 25.4, 84 / 25.4))
    figure.subplots_adjust(left=0.095, right=0.985, bottom=0.275, top=0.855, wspace=0.34)
    handles = {}
    for index, (axis, field, title, ylabel) in enumerate(zip(
            axes, (2, 3), ("(a) Actual MH acceptance", "(b) Candidate-path importance ESS"),
            ("Acceptance (%)", r"Importance ESS/$n$ (%)"), strict=True)):
        for arm, colour, marker, line, label in STYLES:
            ordinate = 100 * values[arm][:, field]
            handle, = axis.plot(temperature, ordinate, color=colour, marker=marker,
                                linestyle=line, linewidth=1.1, markersize=3.5,
                                markerfacecolor="white" if arm == "nelson" else colour,
                                markeredgewidth=0.8, label=label)
            handles[arm] = handle
        axis.set(title=title, xlabel="Temperature $T$", ylabel=ylabel,
                 xlim=(0.84, 2.035), ylim=(0, 70), xticks=(0.87, 1.2, 1.5, 2.0),
                 yticks=(0, 20, 40, 60))
        axis.set_xticklabels(("0.87", "1.2", "1.5", "2.0"))
        axis.grid(color="#D8DCDE", linewidth=0.5, linestyle=":", zorder=0)
        location = (0.10, 0.10, 0.43, 0.23) if index == 0 else (0.53, 0.43, 0.44, 0.30)
        inset = axis.inset_axes(location)
        for arm, colour, marker, line, label in STYLES:
            inset.plot(temperature[zoom], 100 * values[arm][zoom, field], color=colour,
                       marker=marker, linestyle=line, linewidth=0.8, markersize=2.4,
                       markerfacecolor="white" if arm == "nelson" else colour,
                       markeredgewidth=0.6)
        inset.set(xlim=(0.862, 1.008), xticks=(0.87, 0.92, 1.0))
        inset.set_xticklabels(("0.87", "0.92", "1.00"))
        inset.set_ylim((44, 62) if index == 0 else (15, 65))
        inset.set_yticks((45, 55, 60) if index == 0 else (20, 40, 60))
        inset.set_title(r"$0.87\leq T\leq1.00$", fontsize=6.1, pad=2)
        inset.tick_params(axis="both", labelsize=5.6, length=2, pad=1.2)
        inset.grid(color="#E1E3E5", linewidth=0.4, linestyle=":")
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)
    target = axes[0].axhline(50, color="#404040", linestyle=(0, (4, 2)), linewidth=0.85,
                            label="50% project target")
    figure.suptitle(r"$4\times4$ XY model: ten temperatures from the frozen twelve-point scan",
                     fontsize=8.9, y=0.977)
    figure.legend([handles["nelson"], handles["free"], target],
                  ["Nelson", "Free", "50% project target"],
                  loc="lower center", bbox_to_anchor=(0.5, 0.065), ncol=3,
                  frameon=False, handlelength=2.2, columnspacing=1.5)
    figure.text(0.5, 0.026, "Seed 11 | 3,580 retained MH attempts per temperature | 4,096 candidate paths",
                ha="center", fontsize=6.6)
    provenance = {"source": str(SOURCE.relative_to(ROOT)), "sha256": SOURCE_SHA256,
                  "temperatures": temperatures,
                  "shown_temperatures": 10, "all_evaluated_temperatures": 12,
                  "acceptance_denominator": 3580, "importance_denominator": 4096,
                  "insets": "The same seven measured temperatures from 0.87 through 1.0"}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fixed_date = datetime(2026, 11, 20, tzinfo=timezone.utc)
    figure.savefig(OUTPUT, metadata={
        "Title": "Ascending-temperature L4 Free and Nelson acceptance and importance ESS",
        "Author": "Jiaxin Pan", "Subject": json.dumps(provenance, sort_keys=True),
        "CreationDate": fixed_date, "ModDate": fixed_date,
    })
    plt.close(figure)
    print(json.dumps({"output": str(OUTPUT), "archive_crosscheck": archive_check, **provenance}, indent=2))


if __name__ == "__main__":
    main()
