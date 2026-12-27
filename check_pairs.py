"""
Is it the horizon, or just the number of questions?  Reads the runs of pairs_test.py.

  1. R^2 of the grid (row, col) from PC1-2 of h2 for different numbers of trained questions,
     one line per horizon. PCA and R^2 use the trained questions only.
  2. The same runs with 105 questions for every horizon, one line per deal.
  3. Also the same number of actions: 85 questions and 5 actions, with moves down and right
     of 1, 2 or 3 cells.
Printed only: accuracy on the questions that were left out of training, and R^2 from the first
10 PCs with 105 questions (next to the same with the cells shuffled).

Usage:
    python pairs_test.py
    python check_pairs.py
"""

import matplotlib.pyplot as plt
import numpy as np

from check_r2 import POS
from pairs_test import DEALS, MIXES, N_ALL, SETS, path
from plot import participation_ratio, pca, r2_linear

COLOURS = {1: "#9ecae1", 2: "#4a98c9", 3: "#1764ab", 4: "#08306b"}      # light -> dark = longer horizon


def score(A, n, deal):
    d = np.load(path(A, n, deal))
    on = d["trained"] if "trained" in d else np.ones(len(d["state"]), bool)
    H = d["h2"][on]
    unseen = (d["correct"][~on].mean(), d["cards_right"][~on].mean()) if not on.all() else (np.nan, np.nan)
    return r2_linear(pca(H, 2)[0], POS[d["next_state"][on]]).mean(), participation_ratio(H), *unseen, d["exact_acc"]


def main():
    runs = sorted(set(SETS) | {(A, n) for A, n in N_ALL.items()})
    res = {r: np.array([score(*r, deal) for deal in DEALS]) for r in runs}      # deals x measures
    for (A, n), v in res.items():
        print(f"A={A} n={n:3d}: R2 {v[:, 0].round(2)} mean {v[:, 0].mean():.3f} sd {v[:, 0].std():.3f}  "
              f"PR {v[:, 1].mean():.1f}  unseen: all 5 cards right {v[:, 2].mean():.2f}, "
              f"cards right {v[:, 3].mean():.2f}  trained acc {v[:, 4].min():.2f}")

    rng = np.random.default_rng(0)
    for A in N_ALL:
        real, shuffled = [], []
        for deal in DEALS:
            d = np.load(path(A, 105, deal))
            on = d["trained"] if "trained" in d else np.ones(len(d["state"]), bool)
            Z, cell = pca(d["h2"][on], 10)[0], d["next_state"][on]
            real.append(r2_linear(Z, POS[cell]).mean())
            shuffled += [r2_linear(Z, POS[rng.permutation(len(POS))[cell]]).mean() for _ in range(100)]
        print(f"A={A} n=105, 10 PCs: R2 {np.mean(real):.2f}, cells shuffled {np.mean(shuffled):.2f}")

    fig, (ax_n, ax_same, ax_mix) = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
    for A in N_ALL:
        ns = [n for a, n in runs if a == A]
        r2 = np.array([res[(A, n)][:, 0] for n in ns])
        ax_n.errorbar(ns, r2.mean(1), r2.std(1), color=COLOURS[A], marker="o", lw=2, capsize=3, label=f"A = {A}")
    ax_n.set(xlabel="number of questions trained", title="1. Fewer or more questions")
    ax_n.legend(frameon=False, loc="lower right")

    same = np.array([res[(A, 105)][:, 0] for A in N_ALL])                       # horizons x deals
    ax_same.plot(list(N_ALL), same, color="0.7", lw=1.2, marker="o", ms=4)
    ax_same.plot(list(N_ALL), same.mean(1), color="C0", lw=2.5, marker="o", label="average, 105 questions")
    ax_same.plot(list(N_ALL), [res[(A, n)][:, 0].mean() for A, n in N_ALL.items()], color="C1", lw=2, ls="--",
                 marker="s", label="average, all questions (before)")
    ax_same.plot([], [], color="0.7", marker="o", ms=4, label="each deal, 105 questions")
    ax_same.set(xlabel="prediction horizon A", xticks=list(N_ALL), title="2. 105 questions for every A")
    ax_same.legend(frameon=False, loc="lower right")
    for ax in (ax_n, ax_same):
        ax.set(ylabel="R$^2$ of grid (row, col), PC1-2", ylim=(0, 1.03))

    mix = np.array([[score(m, 85, deal)[:2] for deal in DEALS] for m in MIXES])     # mixes x deals x (R2, PR)
    for m, v in zip(MIXES, mix):
        print(f"{m} n=85: R2 {v[:, 0].round(2)} mean {v[:, 0].mean():.3f}  PR {v[:, 1].mean():.1f}")
    ax_mix.plot([1, 2, 3], mix[:, :, 0], color="0.7", lw=1.2, marker="o", ms=4)
    ax_mix.plot([1, 2, 3], mix[:, :, 0].mean(1), color="C0", lw=2.5, marker="o", label="average")
    ax_mix.plot([], [], color="0.7", marker="o", ms=4, label="each deal")
    ax_mix.set(xlabel="cells moved by 'down' and 'right'", xticks=[1, 2, 3], ylim=(0, 1.03),
               ylabel="R$^2$ of grid (row, col), PC1-2", title="3. 85 questions and 5 actions for all")
    ax_mix.legend(frameon=False, loc="lower right")
    for ax in (ax_n, ax_same, ax_mix):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("results/pairs.png", dpi=130)


if __name__ == "__main__":
    main()
