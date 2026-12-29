"""
Longer jumps in the card game, with the same number of actions and questions. Reads the runs of jumps_test.py.
The figure shows the 8 x 8 and 10 x 10 grids; the 5 x 5 runs are only printed.
R2 of the grid (row, col) from PC1-2 of h2, on all trained questions. One grey line per card deal.
Printed only: the same for each deal from the first 10 PCs, next to the same with the cells shuffled.

Usage:
    python jumps_test.py
    python plot_jumps.py
"""

import matplotlib.pyplot as plt
import numpy as np

from jumps_test import DEALS, WORLDS, path, score
from plot import pca, r2_linear

fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
for ax, size in zip(axes, (8, 10)):
    worlds = [w for w in WORLDS if w[0] == size]
    r2 = np.array([[score(*w, d)[0] for d in DEALS] for w in worlds])            # worlds x deals
    x = np.arange(len(worlds))
    ax.plot(x, r2, color="0.7", lw=1.2, marker="o", ms=4)
    ax.plot([], [], color="0.7", marker="o", ms=4, label="each card deal")
    ax.plot(x, r2.mean(1), color="C0", lw=2.5, marker="o", ms=8, label="average")
    for xi, m in zip(x, r2.mean(1)):
        ax.annotate(f"{m:.2f}", (xi, m), xytext=(10, 6), textcoords="offset points", color="C0", weight="bold")
    ax.set(xticks=x, xticklabels=[f"jumps {w[1].replace(',', ', ')}" for w in worlds], xlim=(-0.4, len(worlds) - 0.6),
           ylim=(0, 1.03), ylabel="R$^2$ of grid (row, col), PC1-2",
           title=f"{size} x {size} grid, {worlds[0][2]} questions each")
    ax.legend(frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
fig.savefig("results/jumps.png", dpi=130)

for w in WORLDS:
    size = w[0]
    pos = np.array([divmod(s, size) for s in range(size * size)], float)
    real, mixed = [], []
    for deal in DEALS:
        d = np.load(path(*w, deal))
        Z = pca(d["h2"], 10)[0]
        shuffle = np.random.default_rng(deal).permutation(size * size)
        real.append(r2_linear(Z, pos[d["next_state"]]).mean())
        mixed.append(r2_linear(Z, pos[shuffle[d["next_state"]]]).mean())
    print(w, f"10 PCs: R2 {np.round(real, 2)} mean {np.mean(real):.2f}, cells shuffled {np.mean(mixed):.2f}")
