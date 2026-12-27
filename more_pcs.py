"""
Are PC1 and PC2 enough?  (question from the meeting with Omri Barak)

The lattice pictures only use the top 2 principal components of h2. Here we look at the rest:
  1. how much variance each PC carries;
  2. how R^2 of the grid (row, col) grows when the readout may use the first k PCs. More PCs
     always raise R^2 a little, so we compare with a shuffled baseline: the 25 cells get
     random positions on the grid;
  3. the mean of each PC in every cell of the grid (predictive network, seed 0).
Numbers in 1-2 are means over 5 seeds.

Usage:
    python more_pcs.py              # horizon A = 2
    python more_pcs.py --horizon 1
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from plot import GRID, pca, r2_linear

SEEDS = range(5)
N_PC = 6                                  # PCs shown one by one
KS = np.arange(1, 11)
N_SHUFFLE = 40
CELL_POS = np.c_[np.arange(GRID * GRID) // GRID, np.arange(GRID * GRID) % GRID].astype(float)
STYLE = {"predict": ("C0", "predict next hand"), "autoencode": ("C3", "autoencode (control)")}


def load(mode, A, seed):
    d = np.load(f"results/horizon/{mode}_A{A}_discard_seed{seed}.npz")
    cell = d["next_state"] if mode == "predict" else d["state"]
    Z, var = pca(d["h2"], KS[-1])
    return Z, var, cell


def r2_first_k(Z, target):
    return np.array([r2_linear(Z[:, :k], target).mean() for k in KS])


def measure(mode, A):
    rng = np.random.default_rng(0)
    out = {"var": [], "r2": [], "shuffled": []}
    for seed in SEEDS:
        Z, var, cell = load(mode, A, seed)
        out["var"].append(var)
        out["r2"].append(r2_first_k(Z, CELL_POS[cell]))
        out["shuffled"].append(np.mean([r2_first_k(Z, CELL_POS[rng.permutation(len(CELL_POS))[cell]])
                                        for _ in range(N_SHUFFLE)], axis=0))
    return {k: np.array(v) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizon", type=int, default=2)
    A = parser.parse_args().horizon
    res = {mode: measure(mode, A) for mode in STYLE}

    fig = plt.figure(figsize=(15, 8.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.45, 1])
    ax_var, ax_r2 = top.subplots(1, 2)

    for mode, (c, label) in STYLE.items():
        ax_var.plot(KS, 100 * res[mode]["var"].mean(0), "o-", color=c, lw=2, label=label)
        ax_r2.plot(KS, res[mode]["r2"].mean(0), "o-", color=c, lw=2, label=label)
        ax_r2.plot(KS, res[mode]["shuffled"].mean(0), ":", color=c, lw=2, label=f"{label}, cells shuffled")
    ax_var.set(xlabel="PC", ylabel="share of variance (%)", ylim=(0, None), xticks=KS,
               title="1. How much each PC carries")
    ax_r2.set(xlabel="number of PCs used, k", ylabel="R$^2$ of grid (row, col)", ylim=(0, 1.03), xticks=KS,
              title="2. Grid from the first k PCs")
    ax_var.legend(fontsize=9, frameon=False)
    ax_r2.legend(fontsize=9, frameon=False, loc="center right", bbox_to_anchor=(1, 0.66))

    for ax in (ax_var, ax_r2):
        ax.spines[["top", "right"]].set_visible(False)

    Z, var, landing = load("predict", A, 0)
    axes = bottom.subplots(1, N_PC)
    means = np.stack([Z[landing == k].mean(0) for k in range(GRID * GRID)])
    for j, ax in enumerate(axes):
        m = means[:, j].reshape(GRID, GRID)
        im = ax.imshow(m, cmap="RdBu_r", vmin=-np.abs(means).max(), vmax=np.abs(means).max(),
                       extent=(0.5, GRID + 0.5, GRID + 0.5, 0.5))
        ax.set(title=f"PC{j + 1} ({100 * var[j]:.0f}% var)", xticks=range(1, GRID + 1),
               yticks=range(1, GRID + 1), xlabel="column")
    axes[0].set_ylabel("row")
    bottom.colorbar(im, ax=axes, shrink=0.75, label="mean PC value")
    bottom.suptitle("3. Mean value of each PC in every landing cell (predictive network, seed 0)", fontsize=12)
    top.suptitle(f"Are PC1 and PC2 enough?  Card game, hidden layer h2, horizon A = {A} "
                 f"(1-2: mean over {len(SEEDS)} seeds)", fontsize=13)

    path = f"results/more_pcs_A{A}.png"
    fig.savefig(path, dpi=130)
    print(f"saved {path}")
    for mode, r in res.items():
        print(f"{mode:>10}: var% {np.round(100 * r['var'].mean(0)[:N_PC], 1)}  top-2 {100 * r['var'].mean(0)[:2].sum():.0f}%")
        print(f"{'':>10}  R2 for k = 1..10  {np.round(r['r2'].mean(0), 2)}")
        print(f"{'':>10}  shuffled          {np.round(r['shuffled'].mean(0), 2)}")


if __name__ == "__main__":
    main()
