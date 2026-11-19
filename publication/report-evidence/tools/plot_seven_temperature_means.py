"""Plot seven-temperature means and their existing pointwise 95% intervals.

Run from a public checkout with NumPy and Matplotlib installed:
    python publication/phy4270_final_report_revised/tools/plot_seven_temperature_means.py

The only data input is the published, sanitized job-28965 summary. No models,
private arrays, simulation, new MH decisions, or bootstrap resampling are needed.
Vortex-density means, interval bounds and standard errors are multiplied by
V/2=8 to express the original vortex-pair counting convention. The lower panels
show differences of means only; they do not display a joint confidence interval.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PUBLIC_SUMMARY = 'publication/results/mh_observables.json'
SOURCE_SHA256 = 'cf9d8dad098c0df9e2aa2f4d84b9c1a3f6dda1de8f301fd5d04eb6aaec2c57e4'
TEMPERATURES = (0.87, 1 / 1.12, 0.92, 1.0, 1.2, 1.5, 2.0)
SOURCE_OBSERVABLES = ('vorticity_density', 'energy_per_bond')
OBSERVABLES = ('vortex_pair_count', 'energy_per_bond')


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_points(path: Path):
    """Read the reviewed public export and preserve its actual point estimates."""
    source_hash = digest(path)
    if source_hash != SOURCE_SHA256:
        raise ValueError('Published input differs from the reviewed source fingerprint')
    document = json.loads(path.read_text(encoding='utf-8'))
    scope = document['scope']
    if any(scope[key] != expected for key, expected in
           [('L', 4), ('J', 1), ('training_seed', 11), ('chains', 4),
            ('retained_draws_per_chain', 895), ('retained_records_per_temperature', 3580)]):
        raise ValueError('Expected the reviewed L4 seed11, four-chain saved dataset')
    if not scope['retained_rejection_repeats_included']:
        raise ValueError('Rejected-state repetitions must remain included')
    if (document['bootstrap']['draws'] != 512
            or document['bootstrap']['primary_block_size'] != 64):
        raise ValueError('Expected the existing 512-replicate block-64 analysis')

    frames = document['arms']['nelson']['frames']
    rows = []
    for temperature in TEMPERATURES:
        matches = [frame for frame in frames if frame['temperature'] is not None
                   and math.isclose(frame['temperature'], temperature,
                                    rel_tol=1e-13, abs_tol=1e-15)]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one saved frame at T={temperature}')
        frame = matches[0]
        if frame['retained_count'] != 3580:
            raise ValueError('Retained count differs from the published protocol')
        row = {'temperature': frame['temperature'], 'frame': frame['index']}
        for arm, source in [('nelson', 'mh_estimates'), ('wolff', 'wolff_estimates')]:
            row[arm] = {}
            for observable, source_observable in zip(OBSERVABLES, SOURCE_OBSERVABLES):
                saved = frame[source][source_observable]
                scale = scope['L'] ** 2 / 2 if source_observable == 'vorticity_density' else 1.0
                mean = float(saved['value']) * scale
                interval = np.asarray(saved['ci95'], dtype=float) * scale
                sem = float(saved['bootstrap_sem']) * scale
                if (interval.shape != (2,) or not np.isfinite(interval).all()
                        or not math.isfinite(mean) or not math.isfinite(sem)
                        or sem < 0 or interval[0] > interval[1]):
                    raise ValueError('Invalid saved pointwise interval or estimate')
                # Percentile intervals need not contain the plug-in estimate.
                row[arm][observable] = dict(mean=mean, ci95=interval.tolist(), sem=sem)
        rows.append(row)
    return rows, source_hash


def plot(rows, output: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter

    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif', 'font.size': 8,
        'axes.titlesize': 9, 'axes.labelsize': 8,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5,
        'legend.fontsize': 8, 'pdf.fonttype': 42,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .65, 'xtick.major.width': .65,
        'ytick.major.width': .65,
    })
    fig, axes = plt.subplots(2, 2, figsize=(159 / 25.4, 112 / 25.4),
                             sharex='col', gridspec_kw={'height_ratios': (3, 1.05)})
    fig.subplots_adjust(left=.115, right=.985, bottom=.205, top=.865,
                        wspace=.38, hspace=.14)
    temperature = np.array([row['temperature'] for row in rows])
    styles = [('wolff', '#30343A', 'D', '--', 'Wolff reference'),
              ('nelson', '#118766', 'o', '-', 'Nelson + MH')]
    handles = {}
    titles = ('(a) Mean vortex-pair count', '(b) Mean energy per bond')
    ylabels = (r'$\langle N_v\rangle=\frac{1}{2}\langle\sum_p|q_p|\rangle$',
               r'$\langle H\rangle/(2V)$')
    for column, (observable, title, ylabel) in enumerate(zip(OBSERVABLES, titles, ylabels)):
        top, bottom = axes[0, column], axes[1, column]
        for arm, color, marker, linestyle, label in styles:
            point = np.array([row[arm][observable]['mean'] for row in rows])
            intervals = np.array([row[arm][observable]['ci95'] for row in rows])
            top.vlines(temperature, intervals[:, 0], intervals[:, 1],
                       color=color, linewidth=.9, zorder=2)
            handle, = top.plot(temperature, point, color=color, marker=marker,
                               linestyle=linestyle, linewidth=1.0, markersize=3.7,
                               markerfacecolor='white' if arm == 'nelson' else color,
                               markeredgewidth=.8, label=label, zorder=3)
            handles[arm] = handle
        difference = np.array([row['nelson'][observable]['mean']
                               - row['wolff'][observable]['mean'] for row in rows])
        bottom.axhline(0, color='#5F656A', linewidth=.65, linestyle='--', zorder=1)
        bottom.plot(temperature, difference, color='#118766', marker='o',
                    markerfacecolor='white', markersize=3, markeredgewidth=.75,
                    linewidth=.8, zorder=3)
        half_range = max(float(np.max(np.abs(difference))) * 1.35, .001)
        bottom.set_ylim(-half_range, half_range)
        bottom.set(xlabel='Temperature $T$', ylabel='Nelson - Wolff')
        bottom.yaxis.set_major_locator(MaxNLocator(nbins=3, symmetric=True))
        bottom.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        top.set(title=title, ylabel=ylabel)
        top.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for ax in (top, bottom):
            ax.set_xlim(.83, 2.04)
            ax.set_xticks((.9, 1.2, 1.5, 2.0))
            ax.grid(True, color='#D8DCDE', linewidth=.5, linestyle=':', zorder=0)
    fig.suptitle(r'$4\times4$ XY model: means at seven saved temperatures, seed 11',
                 fontsize=10, y=.975)
    fig.legend([handles['nelson'], handles['wolff']], ['Nelson + MH', 'Wolff reference'],
               loc='lower center', bbox_to_anchor=(.5, .075), ncol=2,
               frameon=False, handlelength=2.4, columnspacing=2.2)
    fig.text(.5, .040, 'Upper bars: pointwise 95% block-bootstrap intervals for means.',
             ha='center', fontsize=7)
    fig.text(.5, .012, 'Lower panels show mean differences. MH records include rejection repeats.',
             ha='center', fontsize=6.8)
    output.parent.mkdir(parents=True, exist_ok=True)
    fixed_date = datetime(2026, 11, 20, tzinfo=timezone.utc)
    fig.savefig(output, metadata={
        'Title': 'L4 Nelson plus MH and Wolff: means and pointwise 95 percent intervals',
        'Subject': 'Existing public estimates; residual means only; no new sampling',
        'Creator': 'Matplotlib; publication/results/mh_observables.json',
        'CreationDate': fixed_date, 'ModDate': fixed_date,
    })
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]
                        / 'figures/l4_nelson_wolff_seven_temperature_means.pdf')
    args = parser.parse_args(argv)
    source = args.root.resolve() / PUBLIC_SUMMARY
    rows, source_hash = load_points(source)
    plot(rows, args.output)
    if digest(source) != source_hash:
        raise ValueError('Public source changed while plotting')
    print(json.dumps(dict(output=str(args.output), source=PUBLIC_SUMMARY,
                          source_sha256=source_hash, temperatures=list(TEMPERATURES),
                          errors='saved pointwise 95% bootstrap intervals, not sample SD',
                          residuals='differences of means only, no confidence intervals',
                          no_new_samples=True, rows=rows), indent=2))


if __name__ == '__main__':
    main()
