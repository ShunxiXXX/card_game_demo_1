"""
Step 3: look inside the trained networks.

For each network we take the hidden activations of all 125 (hand, action) inputs,
project them onto the top 2 principal components, and average the points that
produce the same output hand (predictive net: the NEXT state; autoencoder: the
CURRENT state). That gives 25 points, one per grid state. We then draw a line
between every pair of states that are neighbours on the 5 x 5 grid.

If the hidden layer is organised like the grid, the picture looks like a (bent) mesh.

We also report how well a linear readout of the top-2 PCs recovers the grid
coordinates (R^2), and the participation ratio (PR) of the hidden layer.

Usage:
    python plot.py                # uses layer h2 and seed 0
    python plot.py --layer h1 --seed 1
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

GRID = 5


def pca(H, k):
    Hc = H - H.mean(0)
    _, S, Vt = np.linalg.svd(Hc, full_matrices=False)
    var = S ** 2 / (S ** 2).sum()
    return Hc @ Vt[:k].T, var[:k]


def r2_linear(Z, target):
    """R^2 of a linear (least-squares) readout of target from Z, per target column."""
    Z1 = np.c_[Z, np.ones(len(Z))]
    coef, *_ = np.linalg.lstsq(Z1, target, rcond=None)
    resid = ((target - Z1 @ coef) ** 2).sum(0)
    total = ((target - target.mean(0)) ** 2).sum(0)
    return 1 - resid / total


def participation_ratio(H):
    ev = np.linalg.eigvalsh(np.cov(H.T))
    return ev.sum() ** 2 / (ev ** 2).sum()


def analyse(path, layer, mode):
    d = np.load(path)
    H = d[layer]
    if "grid_size" in d:                  # older result files do not store it (they are 5x5)
        assert int(d["grid_size"]) == GRID
    # which grid state does each row (input pair) "stand for"?
    s = d["next_state"] if mode == "predict" else d["state"]
    rows, cols = s // GRID, s % GRID
    Z, var = pca(H, 2)
    r2 = r2_linear(Z, np.c_[rows, cols].astype(float))
    centroids = np.stack([Z[s == k].mean(0) for k in range(GRID * GRID)])
    return {"Z": Z, "rows": rows, "cols": cols, "centroids": centroids,
            "r2": r2, "var": var, "pr": participation_ratio(H)}


def grid_colour(rows, cols):
    """Colour of a grid cell: redder = larger column, bluer = larger row (0-based)."""
    return np.c_[cols / (GRID - 1), 0.3 * np.ones_like(rows), rows / (GRID - 1)]


def draw_colour_key(ax):
    """The 5 x 5 grid itself, so that dots in the PCA plots can be traced back to a cell."""
    k = np.arange(GRID * GRID)
    rows, cols = k // GRID, k % GRID
    ax.scatter(cols + 1, rows + 1, c=grid_colour(rows, cols), s=60, edgecolor="k")
    ax.set(xlim=(0.4, GRID + 0.6), ylim=(GRID + 0.6, 0.4), aspect="equal",   # row 1 on top
           xticks=range(1, GRID + 1), yticks=range(1, GRID + 1))
    ax.set_xlabel("column (redder = larger)", fontsize=9)
    ax.set_ylabel("row (bluer = larger)", fontsize=9)
    ax.set_title("Colour key:\ntrue position on the grid", fontsize=10)


def draw(ax, res, title):
    C = res["centroids"]
    # mesh lines between grid neighbours
    for r in range(GRID):
        for c in range(GRID):
            k = r * GRID + c
            if c + 1 < GRID:
                ax.plot(*C[[k, k + 1]].T, color="0.6", lw=1, zorder=1)
            if r + 1 < GRID:
                ax.plot(*C[[k, k + GRID]].T, color="0.6", lw=1, zorder=1)
    # thin line from each input to the centroid it belongs to (the mean of the inputs of that cell)
    for z, r, c in zip(res["Z"], res["rows"].astype(int), res["cols"].astype(int)):
        ax.plot(*np.array([z, C[r * GRID + c]]).T, color=grid_colour(r, c), lw=0.9, alpha=0.7, zorder=1.5)
    # individual inputs (faint) and per-state centroids (bold), coloured by grid position
    ax.scatter(*res["Z"].T, c=grid_colour(res["rows"], res["cols"]), s=12, alpha=0.35, zorder=2)
    k = np.arange(GRID * GRID)
    ax.scatter(*C.T, c=grid_colour(k // GRID, k % GRID), s=60, edgecolor="k", zorder=3)
    ax.set_title(f"{title}\nlinear R$^2$ of grid (row, col) from PC1-2: "
                 f"{res['r2'][0]:.2f}, {res['r2'][1]:.2f}", fontsize=10)
    ax.set_xlabel(f"PC1 ({100 * res['var'][0]:.0f}% var)")
    ax.set_ylabel(f"PC2 ({100 * res['var'][1]:.0f}% var)")
    ax.set_xticks([]); ax.set_yticks([])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", choices=["h1", "h2"], default="h2")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pred = analyse(f"results/predict_seed{args.seed}.npz", args.layer, "predict")
    auto = analyse(f"results/autoencode_seed{args.seed}.npz", args.layer, "autoencode")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5), width_ratios=[4, 4, 1.9])
    draw(axes[0], pred, "Predict the NEXT hand")
    draw(axes[1], auto, "Reconstruct the CURRENT hand (autoencoder)")
    draw_colour_key(axes[2])
    fig.suptitle(f"Hidden layer {args.layer} of the card-game network, top-2 PCs "
                 f"(colour = position on the 5x5 grid; grey lines join grid neighbours)", fontsize=11)
    fig.tight_layout()
    out = f"results/lattice_{args.layer}_seed{args.seed}.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")
    for name, res in [("predict", pred), ("autoencode", auto)]:
        print(f"{name:>10}: R2(row, col) = {res['r2'][0]:.2f}, {res['r2'][1]:.2f}   "
              f"PC1+PC2 var = {100 * res['var'].sum():.0f}%   PR = {res['pr']:.1f}")


if __name__ == "__main__":
    main()
