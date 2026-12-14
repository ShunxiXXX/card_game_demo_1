"""
Step 5 (extension): how does the prediction horizon change the hidden representation?

For every run made by sweep_horizon.py we compute, on hidden layer h2 (the last hidden
layer, as in Ratzon & Barak) and on h1:
  - R^2 of a linear readout of the grid (row, col) from the top-2 PCs (we report the mean
    of the two), the "order" measure used in both papers;
  - participation ratio (PR) of the hidden activations: a dimensionality measure.

Saves results/horizon_sweep.png and results/horizon_sweep.md (table, mean +- std over seeds).

Usage:
    python plot_horizon.py
"""

import glob
import re
import sys
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

from plot import analyse, draw

BOUNDARY = "discard"


def collect():
    rows = defaultdict(list)       # (mode, A, layer) -> list of dicts
    for path in sorted(glob.glob(f"results/horizon/*_A*_{BOUNDARY}_seed*.npz")):
        m = re.search(r"(predict|autoencode)_A(\d+)_\w+_seed(\d+)\.npz", path)
        mode, A, seed = m.group(1), int(m.group(2)), int(m.group(3))
        acc = float(np.load(path)["exact_acc"])
        for layer in ("h1", "h2"):
            res = analyse(path, layer, mode)
            rows[(mode, A, layer)].append({"seed": seed, "r2": res["r2"].mean(),
                                           "pr": res["pr"], "acc": acc, "res": res})
    return rows


def summary(rows, mode, layer, key):
    As = sorted({A for (m, A, l) in rows if m == mode and l == layer})
    vals = [np.array([r[key] for r in rows[(mode, A, layer)]]) for A in As]
    return np.array(As), np.array([v.mean() for v in vals]), np.array([v.std() for v in vals])


def main():
    sys.stdout.reconfigure(encoding="utf-8")       # the table has "²" and "±" (Windows consoles)
    rows = collect()
    if not rows:
        raise SystemExit("no results yet: run python sweep_horizon.py first")
    horizons = sorted({A for (_, A, _) in rows})

    fig = plt.figure(figsize=(4 * len(horizons), 8.5))
    gs = fig.add_gridspec(2, len(horizons))
    style = {"predict": ("C0", "predict next hand"), "autoencode": ("C3", "autoencode (control)")}

    # top row: lattice pictures of the predictive network (h2, seed 0) for each horizon
    for i, A in enumerate(horizons):
        ax = fig.add_subplot(gs[0, i])
        run = min(rows[("predict", A, "h2")], key=lambda r: r["seed"])
        draw(ax, run["res"], f"Predict, horizon A = {A}")

    # bottom row: summary curves
    half = len(horizons) // 2 or 1
    ax_r2 = fig.add_subplot(gs[1, :half])
    ax_pr = fig.add_subplot(gs[1, half:])
    for mode, (c, label) in style.items():
        for layer, ls in (("h2", "-"), ("h1", ":")):
            if (mode, horizons[0], layer) not in rows:
                continue
            A, mu, sd = summary(rows, mode, layer, "r2")
            ax_r2.errorbar(A, mu, sd, color=c, ls=ls, marker="o", capsize=3,
                           label=f"{label}, {layer}")
            A, mu, sd = summary(rows, mode, layer, "pr")
            ax_pr.errorbar(A, mu, sd, color=c, ls=ls, marker="o", capsize=3,
                           label=f"{label}, {layer}")
    ax_r2.set(xlabel="prediction horizon A (longest jump of one action)",
              ylabel="R$^2$ of grid (row, col) from top-2 PCs", ylim=(-0.05, 1.05),
              xticks=horizons, title="Is the hidden layer organised like the grid?")
    ax_pr.set(xlabel="prediction horizon A", ylabel="participation ratio",
              xticks=horizons, title="Dimensionality of the hidden layer")
    ax_r2.legend(fontsize=8)
    ax_pr.legend(fontsize=8)
    n_seeds = len(rows[("predict", horizons[0], "h2")])
    fig.suptitle(f"Card game with a longer prediction horizon (5x5 grid, pairs leaving the grid "
                 f"dropped; mean $\\pm$ std over {n_seeds} seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig("results/horizon_sweep.png", dpi=150)
    print("saved results/horizon_sweep.png")

    # table
    lines = ["| objective | A | actions | R² grid, h2 | PR, h2 | R² grid, h1 | PR, h1 | exact-hand acc |",
             "|---|---|---|---|---|---|---|---|"]
    for mode in ("predict", "autoencode"):
        for A in horizons:
            if (mode, A, "h2") not in rows:
                continue
            h2, h1 = rows[(mode, A, "h2")], rows[(mode, A, "h1")]
            f = lambda rs, k: f"{np.mean([r[k] for r in rs]):.2f} ± {np.std([r[k] for r in rs]):.2f}"
            lines.append(f"| {mode} | {A} | {4 * A + 1} | {f(h2, 'r2')} | {f(h2, 'pr')} | "
                         f"{f(h1, 'r2')} | {f(h1, 'pr')} | {f(h2, 'acc')} |")
    table = "\n".join(lines)
    open("results/horizon_sweep.md", "w", encoding="utf-8").write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
