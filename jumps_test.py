"""
Prof. Barak's suggestion in the card game: the same number of actions and questions, but longer jumps.

    5 x 5 grid    jumps {1, 2}, {1, 3} or {1, 4}       9 actions, 125 questions each
    8 x 8 grid    jumps {1, 2, 3} or {1, 3, 5}        13 actions, 544 questions each
    10 x 10 grid  jumps {1, 2, 3} or {1, 3, 5}        13 actions, 940 questions each
(Jump 5 does not fit in the 5 x 5 grid.) Network and training as in train.py, card deals 0..4.
The world with the longest jumps has the fewest questions; from the others, questions are left out at random.

Usage:
    python jumps_test.py                 # trains what is missing, then prints the table
    python jumps_test.py 5 1,2 125 0     # one run: grid size, jumps, number of questions, deal
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

OUT_DIR = "results/jumps"
DEALS = range(5)
WORLDS = [(5, "1,2", 125), (5, "1,3", 125), (5, "1,4", 125), (8, "1,2,3", 544), (8, "1,3,5", 544),
          (10, "1,2,3", 940), (10, "1,3,5", 940)]


def path(size, jumps, n, deal):
    return f"{OUT_DIR}/grid{size}_jumps{jumps.replace(',', '')}_n{n}_deal{deal}.npz"


def run_one(size, jumps, n, deal):
    import torch
    from data import CardGame
    from pairs_test import draw_questions
    from train import (BATCH_SIZE, LR, LR_PATIENCE, MAX_EPOCHS, MIN_DELTA, STEPS_PER_EPOCH,
                       STOP_PATIENCE, CardNet, evaluate)

    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    wanted_jumps = [int(j) for j in jumps.split(",")]
    game = CardGame(grid_size=size, seed=deal, horizon=max(wanted_jumps), boundary="discard")
    X_np, Y_np, labels = game.all_pairs("predict")
    length = np.array([abs(dr) + abs(dc) for dr, dc in game.action_deltas])
    wanted = np.flatnonzero(np.isin(length, [0, *wanted_jumps]))
    keep = np.isin(labels["action"], wanted)
    X_np = X_np[keep][:, [*range(game.n_cards), *(game.n_cards + a for a in wanted)]]
    labels = {k: labels[k][keep] for k in ("state", "action", "next_state")}
    pick = draw_questions(labels, n, np.random.default_rng(1000 + deal))
    X, Y = torch.tensor(X_np[pick]), torch.tensor(Y_np[keep][pick])

    model = CardNet(n_in=X.shape[1], n_out=Y.shape[1])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=LR, alpha=0.95, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=LR_PATIENCE, threshold=MIN_DELTA, threshold_mode="abs")
    best, bad = float("inf"), 0
    for epoch in range(1, MAX_EPOCHS + 1):
        for _ in range(STEPS_PER_EPOCH):
            idx = rng.integers(len(X), size=BATCH_SIZE)
            loss = loss_fn(model(X[idx])[0], Y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val, acc = evaluate(model, X, Y, loss_fn)
        scheduler.step(val)
        best, bad = (val, 0) if val < best - MIN_DELTA else (best, bad + 1)
        if bad >= STOP_PATIENCE:
            break
    with torch.no_grad():
        h2 = model(X)[2].numpy()
    np.savez(path(size, jumps, n, deal), h2=h2, final_loss=val, exact_acc=acc, epochs=epoch,
             jump=length[labels["action"][pick]], **{k: v[pick] for k, v in labels.items()})
    print(f"{size}x{size} jumps {jumps} deal {deal}: {len(X)} questions, {len(wanted)} actions, "
          f"right {acc:.3f}, {epoch} epochs", flush=True)


def score(size, jumps, n, deal):
    """R2 of (row, col) from PC1-2, on all trained questions / only stay and jumps of 1 cell / one mean per
    cell / small jumps with shuffled cells, then PR and accuracy."""
    from plot import participation_ratio, pca, r2_linear
    d = np.load(path(size, jumps, n, deal))
    H, cell, small = d["h2"], d["next_state"], d["jump"] <= 1
    pos = np.array([divmod(s, size) for s in range(size * size)], float)
    fit = lambda h, c: r2_linear(pca(h, 2)[0], pos[c]).mean()
    means = np.array([H[cell == c].mean(0) for c in range(size * size)])
    shuffle = np.random.default_rng(0).permutation(size * size)
    return (fit(H, cell), fit(H[small], cell[small]), fit(means, np.arange(size * size)),
            fit(H[small], shuffle[cell[small]]), participation_ratio(H), float(d["exact_acc"]))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    if len(sys.argv) > 1:
        run_one(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        t0 = time.time()
        todo = [(*w, d) for w in WORLDS[::-1] for d in DEALS if not os.path.exists(path(*w, d))]
        with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 3)) as pool:
            list(pool.map(lambda r: subprocess.run([sys.executable, __file__, *map(str, r)], check=True), todo))
        print(f"{len(todo)} runs in {time.time() - t0:.0f}s")
        for w in WORLDS:
            v = np.array([score(*w, d) for d in DEALS])
            print(f"{w}: R2 all {v[:, 0].round(2)} mean {v[:, 0].mean():.3f} | small jumps {v[:, 1].round(2)} "
                  f"mean {v[:, 1].mean():.3f} | cell means {v[:, 2].mean():.3f} | shuffled {v[:, 3].mean():.2f} | "
                  f"PR {v[:, 4].mean():.1f} | accuracy min {v[:, 5].min():.3f}")
