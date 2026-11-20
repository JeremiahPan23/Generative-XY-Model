"""Draw the matched 32- versus 256-step Nelson comparison from the public table."""

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    evidence = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=evidence / 'l16_followups.csv')
    parser.add_argument('--output', type=Path, default=evidence / 'figures/l16_nelson_grid.pdf')
    args = parser.parse_args()

    with args.input.open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['job'] == '34029']
    if len(rows) != 2 or {row['label'] for row in rows} != {'trained32', 'trained256'}:
        raise ValueError('Expected the two audited training grids for job 34029')
    rows.sort(key=lambda row: int(row['label'][7:]))
    for row in rows:
        if (row['temperature'], row['training_seed'], row['candidates'], row['retained']) != (
                '0.92', '11', '4096', '3580'):
            raise ValueError(f'Unexpected evaluation settings for {row["label"]}')

    plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 8, 'axes.spines.top': False,
                         'axes.spines.right': False, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(159 / 25.4, 79 / 25.4))
    fig.subplots_adjust(left=.105, right=.97, top=.75, bottom=.20, wspace=.40)
    fig.suptitle(r'$16\times16$ Nelson SPS at $T=0.92$', y=.96, fontsize=10)
    fig.text(.5, .855, 'Seed 11 | 15,000 updates per fit | 512 generation steps', ha='center', fontsize=7)
    panels = (
        ('accepted_fraction', '(a) Retained MH acceptance', 'Acceptance (%)', '.2f', 56),
        ('importance_ess_fraction', '(b) Candidate importance ESS/$n$', 'ESS/$n$ (%)', '.4f', 2.5),
    )
    for ax, (key, title, ylabel, decimals, upper) in zip(axes, panels, strict=True):
        values = [100 * float(row[key]) for row in rows]
        bars = ax.bar([0, 1], values, width=.50, color=['#817d90', '#118766'], zorder=3)
        ax.bar_label(bars, labels=[f'{value:{decimals}}%' for value in values], padding=4, fontsize=8)
        ax.set(title=title, ylabel=ylabel, ylim=(0, upper), xlim=(-.52, 1.52),
               xticks=[0, 1], xticklabels=['32 steps', '256 steps'], xlabel='Training grid')
        ax.grid(axis='y', color='#d8dce0', linewidth=.55, zorder=0)
        ax.set_axisbelow(True)
    axes[0].axhline(50, color='#945139', linewidth=.85, linestyle='--')
    axes[0].text(.5, 47, '50% project target', ha='center', va='top', fontsize=7, color='#945139')
    fig.text(.5, .04, '4,096 candidate paths and 3,580 retained MH attempts per setting', ha='center', fontsize=7)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime(2026, 11, 20, tzinfo=timezone.utc)
    fig.savefig(args.output, metadata={'Title': 'Matched L16 Nelson training-grid comparison',
                                      'CreationDate': stamp, 'ModDate': stamp})
    plt.close(fig)


if __name__ == '__main__':
    main()
