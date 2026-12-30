"""
Why is the participation ratio (PR) of h2 near 8 and not 2, although the grid is 2-dimensional?
Horizon A = 2, deal 0, task "predict".

Change the game step by step: card hands -> cell numbers -> choice loss -> no curved activation
functions. One bar per step (mean over 3 seeds), one dot per seed.
Also prints PR for networks with more hidden layers.

Usage (after sweep_horizon.py and onehot_test.py):
    python depth_test.py
    python why_pr.py
"""

import matplotlib.pyplot as plt
import numpy as np

from depth_test import path
from plot import analyse


def score(file):
    res = analyse(file, "h2", "predict")
    return res["pr"], res["r2"].mean()


STEPS = [("card hands\n(our game)", lambda s: path("cards", "curved", 2, s)),
         ("cell numbers\ninstead of hands", lambda s: f"results/onehot/onehot-onehot_A2_seed{s}.npz"),
         ("+ choice loss\n(softmax)", lambda s: path("numbers", "curved", 2, s)),
         ("+ linear\nnetwork", lambda s: path("numbers", "linear", 2, s))]


def bars(ax, labels, values, colour):
    mean = values.mean(0)
    ax.bar(range(len(labels)), mean, width=0.6, color=colour)
    for i, v in enumerate(values.T):
        ax.scatter(np.full(len(v), i), v, s=14, color="0.15", zorder=3)
        ax.annotate(f"{mean[i]:.1f}", (i, v.max()), xytext=(0, 6), textcoords="offset points", ha="center")
    ax.axhline(2, color="0.4", ls=":", lw=1.3, zorder=0, label="PR of a flat map")
    ax.legend(fontsize=10, frameon=False, loc="best")
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel="participation ratio (PR)", ylim=(0, 10))
    ax.spines[["top", "right"]].set_visible(False)


def main():
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    runs = np.array([[score(f(s)) for _, f in STEPS] for s in range(3)])        # seeds x steps x (PR, R2)
    bars(ax, [name for name, _ in STEPS], runs[:, :, 0], "C2")
    ax.set_title("What brings PR down? (A = 2, 3 seeds)")
    fig.savefig("results/why_pr.png", dpi=130)

    for (name, _), pr, r2 in zip(STEPS, runs[:, :, 0].T, runs[:, :, 1].T):
        print(f"{' '.join(name.split()):<32} PR {pr.round(2)} mean {pr.mean():.2f}   R2 {r2.round(3)}")
    for q, net in (("cards", "curved"), ("numbers", "curved"), ("numbers", "linear")):
        for L in (2, 3, 4):
            r = np.array([score(path(q, net, L, s)) for s in range(3)])
            print(f"{q}, {net}, {L} hidden layers: PR {r[:, 0].round(2)} mean {r[:, 0].mean():.2f}   R2 {r[:, 1].round(3)}")


if __name__ == "__main__":
    main()
