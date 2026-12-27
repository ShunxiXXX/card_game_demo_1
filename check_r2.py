"""
Can we trust the R^2 of the grid (row, col) from PC1 and PC2?  Hidden layer h2.

  1. Hide one cell: fit the readout without any question that lands in that cell, then
     guess the cell's position. Repeat for all 25 cells.
  2. Shuffle: give the 25 cells random positions and fit again.
  3. New deals: networks trained with other random hands (deal_test.py).
  4. Do the odd/even stripes of PC3 (seen in more_pcs.py at A = 2) survive a new deal?

Usage:
    python deal_test.py
    python check_r2.py
"""

import matplotlib.pyplot as plt
import numpy as np

from plot import GRID, analyse, draw, pca, r2_linear

N = GRID * GRID
POS = np.c_[np.arange(N) // GRID, np.arange(N) % GRID].astype(float)
HORIZONS = [1, 2, 3, 4]
N_SHUFFLE = 1000


def path(mode, A, deal, seed):
    if deal == 0:
        return f"results/horizon/{mode}_A{A}_discard_seed{seed}.npz"
    return f"results/deals/{mode}_A{A}_deal{deal}_seed{seed}.npz"


def load(mode, A, deal=0, seed=0, k=2):
    d = np.load(path(mode, A, deal, seed))
    return pca(d["h2"], k)[0], d["next_state"] if mode == "predict" else d["state"], d


def r2_small(Z, cell):
    return r2_linear(Z, POS[cell]).mean()


def r2_big(Z, cell):
    return r2_linear(np.stack([Z[cell == c].mean(0) for c in range(N)]), POS).mean()


def hidden_guess(Z, cell):
    """Guess the position of every question from a fit that never saw its cell."""
    X, T, guess = np.c_[Z, np.ones(len(Z))], POS[cell], np.zeros((len(Z), 2))
    for c in range(N):
        out = cell == c
        guess[out] = X[out] @ np.linalg.lstsq(X[~out], T[~out], rcond=None)[0]
    return guess


def r2_hidden(Z, cell):
    T = POS[cell]
    return (1 - ((T - hidden_guess(Z, cell)) ** 2).sum(0) / ((T - T.mean(0)) ** 2).sum(0)).mean()


def r2_shuffled(Z, cell, rng):
    return np.array([r2_linear(Z, POS[rng.permutation(N)[cell]]).mean() for _ in range(N_SHUFFLE)])


def stripes(H, cell):
    """Take the mean h2 of each cell and remove a flat or smoothly bent map (row, col, row^2,
    col^2, row * col). How much of what is left is a difference between odd and even rows /
    columns? Same for 1000 random relabellings of the cells (chance)."""
    M = np.stack([H[cell == c].mean(0) for c in range(N)])
    smooth = np.c_[np.ones(N), POS, POS ** 2, POS[:, 0] * POS[:, 1]]
    res = lambda Y: Y - smooth @ np.linalg.lstsq(smooth, Y, rcond=None)[0]
    R = res(M)

    def share(par):
        P = res(par)
        return ((P @ np.linalg.lstsq(P, R, rcond=None)[0]) ** 2).sum() / (R ** 2).sum()
    rng = np.random.default_rng(0)
    parity = POS % 2
    return share(parity), np.array([share(parity[rng.permutation(N)]) for _ in range(N_SHUFFLE)])


def main():
    rng = np.random.default_rng(0)
    seeds, deals = range(5), range(5)
    fig = plt.figure(figsize=(15, 9), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.35, 1])
    ax_hide, ax_deal = top.subplots(1, 2)

    # 1 + 2: predictive network, deal 0, mean over 5 seeds
    normal, hidden, chance = [], [], []
    for A in HORIZONS:
        runs = [load("predict", A, 0, s)[:2] for s in seeds]
        normal.append(np.mean([r2_small(*r) for r in runs]))
        hidden.append(np.mean([r2_hidden(*r) for r in runs]))
        chance.append(r2_shuffled(*runs[0], rng))
        print(f"predict A={A}: R2 {normal[-1]:.3f} (big dots {np.mean([r2_big(*r) for r in runs]):.3f}), "
              f"cell hidden {hidden[-1]:.3f}, shuffled mean {chance[-1].mean():.2f}, max {chance[-1].max():.2f}")
    ax_hide.plot(HORIZONS, normal, "o-", color="C0", lw=2, label="usual R$^2$")
    ax_hide.plot(HORIZONS, hidden, "s--", color="C1", lw=2, label="each cell guessed while hidden from the fit")
    ax_hide.plot(HORIZONS, [c.mean() for c in chance], ":", color="0.35", lw=2, label="cells shuffled, average")
    ax_hide.plot(HORIZONS, [c.max() for c in chance], "^:", color="0.6", lw=1.5,
                 label=f"cells shuffled, best of {N_SHUFFLE}")
    ax_hide.set_title("1. Hide a cell, or shuffle the cells (predictive network, deal 0)")

    # 3: five seeds with one deal next to five deals with one seed
    for mode, c, name in (("predict", "C0", "predict"), ("autoencode", "C3", "autoencode")):
        for shift, marker, kind, runs in ((-0.09, "o", "same deal, 5 seeds", [(0, s) for s in seeds]),
                                          (0.09, "D", "5 deals, same seed", [(d, 0) for d in deals])):
            for A in HORIZONS:
                r2 = np.array([r2_small(*load(mode, A, *r)[:2]) for r in runs])
                ax_deal.scatter(np.full(5, A + shift), r2, marker=marker, s=38, edgecolor=c,
                                facecolor=c if marker == "o" else "white", linewidth=1.4,
                                label=f"{name}, {kind}" if A == 1 else None)
                print(f"{mode} A={A} {kind}: {np.round(r2, 3)}  mean {r2.mean():.3f}  std {r2.std():.3f}")
    ax_deal.set_title("2. New hands of cards")
    for ax in (ax_hide, ax_deal):
        ax.set(xlabel="prediction horizon A", ylabel="R$^2$ of grid (row, col), PC1-2",
               ylim=(-0.03, 1.03), xticks=HORIZONS)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9, frameon=False, loc="center right", bbox_to_anchor=(1, 0.58))

    for deal, ax in zip(deals, bottom.subplots(1, 5)):
        res = analyse(path("predict", 2, deal, 0), "h2", "predict")
        draw(ax, res, "")
        ax.set_title(f"deal {deal}, R$^2$ = {res['r2'].mean():.2f}", fontsize=11)
    bottom.suptitle("3. The map with five different deals (predict, A = 2; redder = larger column, "
                    "bluer = larger row)", fontsize=12)
    fig.savefig("results/check_r2.png", dpi=130)

    print("\nodd/even stripes: share of the cell means left after removing a smooth map")
    for A in HORIZONS:
        out = [stripes(d["h2"], cell) for _, cell, d in (load("predict", A, deal) for deal in deals)]
        print(f"A={A}: deals 0-4 {np.round([o[0] for o in out], 2)}  chance {out[0][1].mean():.2f}, "
              f"highest of {5 * N_SHUFFLE} {max(o[1].max() for o in out):.2f}")


if __name__ == "__main__":
    main()
