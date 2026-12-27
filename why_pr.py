"""
Why is the participation ratio (PR) of h2 near 8 and not 2, although the grid is 2-dimensional?
Horizon A = 2, deal 0, task "predict".

  1. Put the network back together piece by piece: only a flat map (each question replaced by a
     linear function of row and column), a bent map, the mean of each cell, the full network.
  2. Change the game step by step: card hands -> cell numbers -> choice loss -> no curved
     activation functions.
  3. The maps of the four networks in 2 (seed 0).
Also prints PR for networks with more hidden layers.

Usage (after sweep_horizon.py and onehot_test.py):
    python depth_test.py
    python why_pr.py
"""

import matplotlib.pyplot as plt
import numpy as np

from check_r2 import N, POS
from depth_test import path
from plot import analyse, draw, participation_ratio


def fit(X, H):
    return X @ np.linalg.lstsq(X, H, rcond=None)[0]


def pieces(file):
    """PR of the flat map, the bent map, the cell means, and the full layer."""
    d = np.load(file)
    H, cell = d["h2"], d["next_state"]
    p = POS[cell] - POS[cell].mean(0)
    flat = np.c_[np.ones(len(H)), p]
    bent = np.c_[flat, p ** 2, p[:, 0] * p[:, 1]]
    return [participation_ratio(M) for M in (fit(flat, H), fit(bent, H), fit(np.eye(N)[cell], H), H)]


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
    fig = plt.figure(figsize=(14, 9.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.1, 1])
    ax_in, ax_change = top.subplots(1, 2)
    split = np.array([pieces(path("cards", "curved", 2, s)) for s in range(5)])
    bars(ax_in, ["flat map\nonly", "+ bending", "+ each cell's\nown features", "+ differences within\na cell (full network)"],
         split, "C0")
    ax_in.set_title("1. What is inside our network? (5 seeds)")
    runs = np.array([[score(f(s)) for _, f in STEPS] for s in range(3)])        # seeds x steps x (PR, R2)
    bars(ax_change, [name for name, _ in STEPS], runs[:, :, 0], "C2")
    ax_change.set_title("2. What brings PR down? (3 seeds)")
    for ax, (name, f) in zip(bottom.subplots(1, 4), STEPS):
        res = analyse(f(0), "h2", "predict")
        draw(ax, res, "")
        ax.set_title(f"{name}\nPR = {res['pr']:.1f}, R$^2$ = {res['r2'].mean():.2f}", fontsize=10)
    bottom.suptitle("3. The maps of the same four networks (seed 0; redder = larger column, bluer = larger row)",
                    fontsize=12)
    fig.savefig("results/why_pr.png", dpi=130)

    print("pieces:", split.mean(0).round(2))
    for (name, _), pr, r2 in zip(STEPS, runs[:, :, 0].T, runs[:, :, 1].T):
        print(f"{' '.join(name.split()):<32} PR {pr.round(2)} mean {pr.mean():.2f}   R2 {r2.round(3)}")
    for q, net in (("cards", "curved"), ("numbers", "curved"), ("numbers", "linear")):
        for L in (2, 3, 4):
            r = np.array([score(path(q, net, L, s)) for s in range(3)])
            print(f"{q}, {net}, {L} hidden layers: PR {r[:, 0].round(2)} mean {r[:, 0].mean():.2f}   R2 {r[:, 1].round(3)}")


if __name__ == "__main__":
    main()
