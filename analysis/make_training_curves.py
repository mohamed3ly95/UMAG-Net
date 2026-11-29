#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Rebuild Figures 7-9 (validation curves) from results/training_logs.csv.

For every dataset and metric the plot shows the mean over the three seeds;
UMAG-Net is drawn thick with a one-standard-deviation band, the baselines are
thin.  A shared legend strip is written once, because the four panels of each
manuscript figure are assembled from four separate PDFs.

    python analysis/make_training_curves.py --out figures_out
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DEFAULT_CSV = HERE.parent / 'results' / 'training_logs.csv'

METRICS = {'Dice': 'dice', 'IoU': 'iou', 'HD95': 'hd95'}
LABELS = {'Dice': 'Dice', 'IoU': 'IoU', 'HD95': 'HD95 (mm)'}
PREFIX = {'ACDC': 'ACDC', 'BUSI': 'BUSI', 'Kvasir-SEG': 'Kvasir', 'LGG-MRI': 'LGG'}

PALETTE = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b',
           '#e377c2', '#7f7f7f', '#bcbd22', '#17becf', '#aec7e8', '#ffbb78',
           '#98df8a', '#ff9896']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.labelsize': 10.5,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.linewidth': 0.8,
})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=str(DEFAULT_CSV))
    ap.add_argument('--out', default='figures_out')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.csv)
    d['model'] = d['model'].replace({'UniverSeg-v2': 'UniverSeg', 'VMUNet': 'VM-UNet'})

    models = sorted(d['model'].unique())
    models = ['UMAG-Net'] + [m for m in models if m != 'UMAG-Net']
    colors = {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}

    for metric, col in METRICS.items():
        for ds, g in d.groupby('dataset'):
            fig, ax = plt.subplots(figsize=(4.4, 3.15))
            for m in models:
                sub = g[g['model'] == m]
                if sub.empty:
                    continue
                piv = sub.pivot_table(index='epoch', columns='seed', values=col)
                mean, sd = piv.mean(axis=1), piv.std(axis=1, ddof=0)
                if m == 'UMAG-Net':
                    ax.plot(mean.index, mean.values, color='black', lw=2.0,
                            marker='o', ms=2.4, zorder=5)
                    ax.fill_between(mean.index, mean - sd, mean + sd,
                                    color='black', alpha=0.16, lw=0, zorder=4)
                else:
                    ax.plot(mean.index, mean.values, color=colors[m], lw=1.0,
                            alpha=0.9, zorder=2)

            ax.set_xlabel('Epoch')
            ax.set_ylabel(LABELS[metric])
            ax.set_xlim(1, 20)
            ax.set_xticks(list(range(1, 21, 2)))
            if metric in ('Dice', 'IoU'):
                ax.set_ylim(0, 1)
            ax.grid(True, color='0.85', lw=0.6)
            ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)
            fig.subplots_adjust(left=0.175, right=0.985, bottom=0.185, top=0.945)
            name = f'{PREFIX.get(ds, ds)}_{metric}.pdf'
            fig.savefig(out / name)
            plt.close(fig)
            print('written', name)

    fig = plt.figure(figsize=(7.2, 0.9))
    handles = []
    for m in models:
        if m == 'UMAG-Net':
            handles.append(Line2D([0], [0], color='black', lw=2.0, marker='o', ms=3,
                                  label='UMAG-Net (proposed)'))
        else:
            handles.append(Line2D([0], [0], color=colors[m], lw=1.4, label=m))
    fig.legend(handles=handles, loc='center', ncol=4, frameon=False, fontsize=8.5,
               handlelength=1.8, columnspacing=1.6, labelspacing=0.5)
    fig.savefig(out / 'Legend_Models.pdf', bbox_inches='tight', pad_inches=0.02)
    print('written Legend_Models.pdf')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
