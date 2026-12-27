"""
Follow-up test: why does the participation ratio (PR) stay around 8 in the card game?

In the card game, both the input and the target are 5-card hands. Here we replace the
hands by one-hot vectors (each state gets its own number), on one side at a time:

    hands-hands    the original card game          (binary cross-entropy)
    onehot-hands   only the INPUT is one-hot       (binary cross-entropy)
    hands-onehot   only the TARGET is one-hot      (binary cross-entropy)
    onehot-onehot  both are one-hot                (binary cross-entropy)
    onehot-ce      both are one-hot, softmax cross-entropy, the loss used by
                   Ratzon & Barak (arXiv 2511.09290)

Same network, optimiser and stopping rule as train.py. The task is always "predict".

Usage:
    python onehot_test.py                      # all conditions, A = 1..4, seeds 0..2
    python onehot_test.py --cond onehot-ce --horizons 2 --seeds 0     # a single run
    python onehot_test.py --table              # only print the table of finished runs
"""

import argparse
import glob
import itertools
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CONDITIONS = ["hands-hands", "onehot-hands", "hands-onehot", "onehot-onehot", "onehot-ce"]
OUT_DIR = "results/onehot"


def run_one(cond, A, seed):
    """Train one network and save its last hidden layer."""
    import torch
    import torch.nn as nn
    from data import CardGame
    from train import (BATCH_SIZE, LR, LR_PATIENCE, MAX_EPOCHS, MIN_DELTA,
                       STEPS_PER_EPOCH, STOP_PATIENCE, CardNet)

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    game = CardGame(seed=0, horizon=A, boundary="discard")
    _, _, labels = game.all_pairs("predict")
    states, actions, next_states = labels["state"], labels["action"], labels["next_state"]

    # what the network sees, and what it has to predict
    hands = game.obs                                            # 25 x 40, five 1s per row
    onehot = np.eye(game.n_states, dtype=np.float32)            # 25 x 25, one 1 per row
    obs_in = onehot if cond.startswith("onehot") else hands
    obs_out = hands if cond.endswith("hands") else onehot
    action_code = np.eye(game.n_actions, dtype=np.float32)

    X = torch.tensor(np.concatenate([obs_in[states], action_code[actions]], axis=1))
    Y = torch.tensor(obs_out[next_states])
    n_ones = int(Y[0].sum())                                    # 5 for hands, 1 for one-hot

    if cond == "onehot-ce":
        loss_fn = lambda logits, y: nn.functional.cross_entropy(logits, y.argmax(1))
    else:
        loss_fn = nn.BCEWithLogitsLoss()

    model = CardNet(n_in=X.shape[1], n_out=Y.shape[1])
    optimizer = torch.optim.RMSprop(model.parameters(), lr=LR, alpha=0.95, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=LR_PATIENCE, threshold=MIN_DELTA, threshold_mode="abs")

    best, bad_epochs = float("inf"), 0
    for epoch in range(1, MAX_EPOCHS + 1):
        for _ in range(STEPS_PER_EPOCH):
            idx = rng.integers(len(X), size=BATCH_SIZE)
            loss = loss_fn(model(X[idx])[0], Y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            logits, _, h2 = model(X)
            val_loss = loss_fn(logits, Y).item()
            top = torch.zeros_like(Y).scatter_(1, logits.topk(n_ones, dim=1).indices, 1.0)
            acc = (top == Y).all(dim=1).float().mean().item()
        scheduler.step(val_loss)
        if val_loss < best - MIN_DELTA:
            best, bad_epochs = val_loss, 0
        else:
            bad_epochs += 1
            if bad_epochs >= STOP_PATIENCE:
                break

    os.makedirs(OUT_DIR, exist_ok=True)
    path = f"{OUT_DIR}/{cond}_A{A}_seed{seed}.npz"
    np.savez(path, h2=h2.numpy(), final_loss=val_loss, exact_acc=acc, epochs=epoch, **labels)
    print(f"{cond}, A={A}, seed {seed}: accuracy {acc:.2f}, loss {val_loss:.5f}, "
          f"{epoch} epochs; saved {path}", flush=True)


def print_table():
    from plot import GRID, participation_ratio, pca, r2_linear

    results = {}
    for path in glob.glob(f"{OUT_DIR}/*.npz"):
        cond, A = re.search(r"([a-z-]+)_A(\d+)_seed\d+\.npz", path).groups()
        d = np.load(path)
        grid = np.c_[d["next_state"] // GRID, d["next_state"] % GRID].astype(float)
        Z, var = pca(d["h2"], 2)
        results.setdefault((cond, int(A)), []).append(
            (r2_linear(Z, grid).mean(), participation_ratio(d["h2"]), var.sum(), float(d["exact_acc"])))

    print("| condition (input-target) | A | R2 of grid | PR | PC1+PC2 variance | accuracy | seeds |")
    print("|---|---|---|---|---|---|---|")
    for cond in CONDITIONS:
        for A in range(1, 5):
            if (cond, A) in results:
                r = np.array(results[(cond, A)])
                m, s = r.mean(0), r.std(0)
                print(f"| {cond} | {A} | {m[0]:.2f} +- {s[0]:.2f} | {m[1]:.1f} +- {s[1]:.1f} | "
                      f"{100 * m[2]:.0f}% | {m[3]:.2f} | {len(r)} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cond", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--table", action="store_true", help="only print the table")
    args = parser.parse_args()

    if not args.table:
        runs = list(itertools.product(args.cond, args.horizons, args.seeds))
        if len(runs) == 1:
            run_one(*runs[0])
            return                              # use --table to see the summary

        def launch(run):                        # several runs: one process each, in parallel
            cond, A, seed = run
            subprocess.run([sys.executable, __file__, "--cond", cond,
                            "--horizons", str(A), "--seeds", str(seed)], check=True)

        print(f"{len(runs)} runs, {args.jobs} at a time", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(launch, runs))
    print_table()


if __name__ == "__main__":
    main()
