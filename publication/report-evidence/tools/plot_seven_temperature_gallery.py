"""Plot fixed saved L4 Nelson+MH and Wolff configurations at seven temperatures.

Run from any directory with the project Python environment:
    python publication/phy4270_final_report_revised/tools/plot_seven_temperature_gallery.py

Selection uses chains 0 and 1 with an independent record-index draw for each
method/chain/temperature, from the fixed NumPy RNG seed 20261120. No rerolling,
simulation, MH update, observable screening, or global-angle alignment occurs.
The default redraw needs only the small public record JSON, NumPy and Matplotlib.
Use --from-local to verify original array hashes and export those selected records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
REPORT = Path(__file__).resolve().parents[1]


FRAMES = (12, 10, 8, 6, 5, 4, 3)
TEMPERATURES = (0.87, 1 / 1.12, 0.92, 1.0, 1.2, 1.5, 2.0)
LABELS = ("0.870", "0.893", "0.920", "1.000", "1.200", "1.500", "2.000")
NELSON_DIR = ROOT / "results/sps_intermediate/efficiency_28965/nelson"
WOLFF = ROOT / "results/sps_intermediate/cluster_full_28922/wolff/frames.npz"
OUTPUT = REPORT / "figures/l4_nelson_wolff_seven_temperature_gallery.pdf"
EVIDENCE = REPORT.parent / "report-evidence/l4_gallery_records.json"
if (REPORT / "report-evidence/l4_gallery_records.json").is_file():
    EVIDENCE = REPORT / "report-evidence/l4_gallery_records.json"
SELECTION_SEED = 20261120
ROW_KEYS = ("nelson_mh_chain1", "nelson_mh_chain2", "wolff_chain1", "wolff_chain2")


def calculate_vorticity(theta):
    """Original periodic charge convention, traversing +y,+x,-y,-x.

    With origin='lower' this contour is clockwise. Both signs are retained;
    absolute counts do not depend on the choice of contour orientation.
    """
    theta = np.asarray(theta, dtype=np.float64)
    up = np.roll(theta, -1, axis=-2)
    right = np.roll(theta, -1, axis=-1)
    corner = np.roll(up, -1, axis=-1)
    wrap = lambda value: (value + np.pi) % (2 * np.pi) - np.pi
    return np.rint((wrap(up - theta) + wrap(corner - up)
                    + wrap(right - corner) + wrap(theta - right)) / (2 * np.pi)).astype(int)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected_indices():
    rng = np.random.default_rng(SELECTION_SEED)
    return [[int(rng.integers(895 if row < 2 else 4096)) for _ in FRAMES]
            for row in range(4)]


def export_local_records(evidence):
    """Copy only the 28 plotted records; leave full saved arrays unchanged."""
    pins = json.loads((ROOT / "results/sps_intermediate/audit_28965/validation.json")
                      .read_text(encoding="utf-8"))["hash_integrity"]["verified_file_sha256"]
    checked = {}
    def check(path):
        name = path.relative_to(ROOT).as_posix()
        actual = sha256(path)
        if actual != pins[name]:
            raise ValueError(f"Original data hash mismatch: {name}")
        checked[name] = actual
    check(WOLFF)
    with np.load(WOLFF, allow_pickle=False) as archive:
        wolff = archive["theta"].copy()
        beta = archive["beta"].copy()
    if wolff.shape != (4, 4096, 13, 4, 4):
        raise ValueError(f"Unexpected Wolff array shape {wolff.shape}")
    retained = {}
    for frame, temperature in zip(FRAMES, TEMPERATURES, strict=True):
        if not np.isclose(beta[frame], 1 / temperature, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Wrong saved temperature for frame {frame}")
        path = NELSON_DIR / f"mh_frame_{frame:02d}.npz"
        check(path)
        with np.load(path, allow_pickle=False) as archive:
            retained[frame] = archive["theta"].copy()
        if retained[frame].shape != (4, 895, 4, 4):
            raise ValueError(f"Unexpected retained MH shape for frame {frame}")
    # Independently compare the self-contained plotting formula to the frozen
    # project function before exporting the public record subset.
    check(ROOT / "src/xy_observables.py")
    sys.path.insert(0, str(ROOT / "src"))
    from xy_observables import calculate_vorticity as frozen_charge
    indices = selected_indices()
    records = []
    for row, key in enumerate(ROW_KEYS):
        method, chain = ("nelson_mh" if row < 2 else "wolff"), row % 2
        for column, (frame, temperature) in enumerate(zip(FRAMES, TEMPERATURES, strict=True)):
            draw = indices[row][column]
            theta = (retained[frame][chain, draw] if row < 2
                     else wolff[chain, draw, frame]).astype(np.float64)
            charge = calculate_vorticity(theta)
            if not np.array_equal(charge, frozen_charge(theta)):
                raise ValueError("Public charge formula differs from frozen implementation")
            records.append(dict(row=key, method=method, chain_index_zero_based=chain,
                                record_index_zero_based=draw, frame_index=frame,
                                temperature=temperature, theta=theta.tolist(),
                                plaquette_charge=charge.tolist()))
    for name, expected in checked.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Original input changed during export: {name}")
    payload = dict(format_version=1, L=4, model_training_seed=11,
                   selection_seed=SELECTION_SEED,
                   selection="One index draw per method, chain and temperature; no rerolling or observable screening",
                   angle_convention="theta[y,x]; spin=(cos(theta),sin(theta)); +y points upward",
                   charge_convention="Clockwise contour +y,+x,-y,-x, periodic principal angle differences",
                   records=records)
    evidence.parent.mkdir(parents=True, exist_ok=True)
    evidence.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def load_configurations(evidence):
    payload = json.loads(evidence.read_text(encoding="utf-8"))
    if payload.get("L") != 4 or payload.get("selection_seed") != SELECTION_SEED:
        raise ValueError("Wrong public record geometry or selection seed")
    records = payload["records"]
    if len(records) != 28:
        raise ValueError("Expected exactly 28 public gallery records")
    examples, indices = [[], [], [], []], selected_indices()
    for position, record in enumerate(records):
        row, column = divmod(position, 7)
        method = "nelson_mh" if row < 2 else "wolff"
        if (record["row"] != ROW_KEYS[row] or record["method"] != method
                or record["chain_index_zero_based"] != row % 2
                or record["record_index_zero_based"] != indices[row][column]
                or record["frame_index"] != FRAMES[column]
                or record["temperature"] != TEMPERATURES[column]):
            raise ValueError("Public record identity differs from fixed RNG selection")
        theta = np.array(record["theta"], dtype=np.float64)
        if theta.shape != (4, 4) or not np.isfinite(theta).all():
            raise ValueError("Expected finite 4 x 4 actual angle records")
        charge = calculate_vorticity(theta)
        if (not np.array_equal(charge, record["plaquette_charge"])
                or charge.sum() != 0 or np.any(np.abs(charge) > 1)):
            raise ValueError("Public plaquette charge is inconsistent")
        examples[row].append(theta)
    return examples


def draw_configuration(axis, theta, normalization):
    axis.imshow(theta, origin="lower", cmap="hsv", norm=normalization,
                interpolation="nearest", extent=(-0.5, 3.5, -0.5, 3.5))
    yy, xx = np.indices((4, 4))
    axis.quiver(xx, yy, np.cos(theta), np.sin(theta), color="#171717",
                angles="xy", scale_units="xy", scale=1.65, pivot="middle",
                width=0.008, headwidth=3.0, headlength=3.4, headaxislength=3.0)
    charge = calculate_vorticity(theta)
    for sign, marker, colour in ((1, "o", "#bd1740"), (-1, "D", "#1453ab")):
        locations = np.argwhere(charge == sign)
        if len(locations):
            # Boundary plaquettes wrap to the left/bottom edge of the periodic tile.
            x = (locations[:, 1] + 1) % 4 - 0.5
            y = (locations[:, 0] + 1) % 4 - 0.5
            axis.scatter(x, y, marker=marker, s=15, facecolor="white", edgecolor="white",
                         linewidth=1.2, clip_on=False, zorder=4)
            axis.scatter(x, y, marker=marker, s=9, facecolor="white", edgecolor=colour,
                         linewidth=0.85, clip_on=False, zorder=5)
    axis.set(xlim=(-0.5, 3.5), ylim=(-0.5, 3.5), xticks=[], yticks=[])
    for spine in axis.spines.values():
        spine.set_linewidth(0.45)
        spine.set_edgecolor("#4d4d4d")
    return int((charge == 1).sum()), int((charge == -1).sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--from-local", action="store_true",
                        help="Verify original archived arrays and export only plotted records")
    args = parser.parse_args()
    if args.from_local:
        export_local_records(args.evidence)
    examples = load_configurations(args.evidence)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.0,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False, "savefig.transparent": False,
    })
    figure = plt.figure(figsize=(159 / 25.4, 109 / 25.4), facecolor="white")
    grid = figure.add_gridspec(4, 7, left=0.132, right=0.985, bottom=0.17, top=0.91,
                              wspace=0.13, hspace=0.21)
    normalization = colors.Normalize(-np.pi, np.pi)
    row_keys = ROW_KEYS
    row_labels = ("Nelson + MH\nchain 1", "Nelson + MH\nchain 2", "Wolff\nchain 1", "Wolff\nchain 2")
    counts = {key: [] for key in row_keys}
    for row, method in enumerate(row_keys):
        for column, theta in enumerate(examples[row]):
            axis = figure.add_subplot(grid[row, column])
            counts[method].append(draw_configuration(axis, theta, normalization))
            if row == 0:
                axis.set_title(LABELS[column], fontsize=7.1, pad=5)
        position = axis.get_position()
        figure.text(0.011, (position.y0 + position.y1) / 2, row_labels[row],
                    ha="left", va="center", fontsize=6.5, linespacing=1.45)
    figure.text(0.56, 0.978, "Temperature $T$ (ascending)", ha="center", va="top", fontsize=7.5)
    color_axis = figure.add_axes((0.39, 0.085, 0.36, 0.022))
    bar = figure.colorbar(plt.cm.ScalarMappable(norm=normalization, cmap="hsv"),
                         cax=color_axis, orientation="horizontal", ticks=(-np.pi, 0, np.pi))
    bar.ax.set_xticklabels((r"$-\pi$", "0", r"$\pi$"), fontsize=6.6)
    bar.ax.tick_params(length=2, width=0.5, pad=1.5)
    bar.outline.set_linewidth(0.45)
    figure.text(0.329, 0.096, r"Angle $\theta$", ha="right", va="center", fontsize=7.0)
    legend = [
        Line2D([], [], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#bd1740", markersize=3.5, label=r"$q=+1$"),
        Line2D([], [], marker="D", color="none", markerfacecolor="white",
               markeredgecolor="#1453ab", markersize=3.2, label=r"$q=-1$"),
    ]
    figure.legend(handles=legend, loc="lower right", bbox_to_anchor=(0.989, 0.045),
                  frameon=False, fontsize=6.4, borderpad=0, handlelength=0.8,
                  handletextpad=0.35, labelspacing=0.35)
    figure.text(0.132, 0.012, r"$4\times4$ periodic lattice  |  Independently indexed saved records, fixed seed 20261120",
                fontsize=6.1, color="#4d4d4d", ha="left", va="bottom")
    provenance = {
        "temperature_frames": list(FRAMES), "temperatures": list(TEMPERATURES),
        "chain_indices_zero_based": [0, 1], "selection_seed": SELECTION_SEED,
        "record_indices_zero_based_by_row": dict(zip(ROW_KEYS, selected_indices(), strict=True)),
        "public_record_file": args.evidence.name, "public_record_sha256": sha256(args.evidence),
        "charges_plus_minus_per_panel": counts,
        "row_order": list(row_keys),
        "selection": "Fixed-seed record index per method/chain/temperature, no reroll, screening, rotation or simulation",
        "identical_theta_record_pairs": [
            [i, j] for i in range(28) for j in range(i + 1, 28)
            if np.array_equal(np.asarray(examples).reshape(28, 4, 4)[i],
                              np.asarray(examples).reshape(28, 4, 4)[j])],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, format="pdf", metadata={
        "Title": "Saved Nelson+MH and Wolff configurations at seven matched temperatures (L=4)",
        "Author": "Jiaxin Pan", "Subject": json.dumps(provenance, sort_keys=True),
        "Keywords": "saved configurations, same-size validation, fixed-index gallery",
        "CreationDate": None, "ModDate": None,
    })
    plt.close(figure)
    print(json.dumps({"output": str(args.output), **provenance}, indent=2))


if __name__ == "__main__":
    main()
