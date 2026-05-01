"""
Plot ROC curves for all four models on a single comparison figure.
Reads *_roc.json files saved by evaluate.py.

Usage:
    python plot_roc.py
    python plot_roc.py --output outputs/results/roc_comparison.png
"""

import json
import glob
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Model display names, result directories, and line colours
MODELS = [
    ('UNet',                    'outputs/results/unet'),
    ('ScatteringUNet J=1',      'outputs/results/scattering_j1'),
    ('CovariantScatteringUNet', 'outputs/results/covariant'),
    ('ScatteringUNet J=2',      'outputs/results/scattering_j2'),
]
COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


def load_roc(result_dir: str) -> dict:
    files = glob.glob(str(Path(result_dir) / '*_roc.json'))
    if not files:
        raise FileNotFoundError(f"No *_roc.json in {result_dir}. Run evaluate.py first.")
    with open(files[0]) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs/results/roc_comparison.png')
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(7, 6))

    for (label, result_dir), color in zip(MODELS, COLORS):
        data = load_roc(result_dir)
        ax.plot(data['fpr'], data['tpr'], lw=2, color=color,
                label=f"{label}  (AUC = {data['auc']:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12)
    ax.set_title('ROC Curves — Nodule Detection\nLIDC-IDRI Test Set (n=34,181)', fontsize=13)
    ax.legend(loc='lower right', fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    plt.tight_layout()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150)
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
