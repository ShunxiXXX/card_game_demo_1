"""
Why does the participation ratio (PR) stay near 8 and not 2?  Part 2: change the network.
(Part 1, changing the cards to one-hot cell numbers and the loss, is onehot_test.py.)

Horizon A = 2, deal 0, task "predict". Two kinds of questions:
    cards     5-card hands in and out, binary cross-entropy (the card game)
    numbers   one-hot cell number in and out, softmax cross-entropy (as in Ratzon & Barak)
Two kinds of networks, with 2, 3 or 4 hidden layers of 100 units:
    curved    sigmoid in the first hidden layer, tanh in the others (as in train.py)
    linear    no activation function. Only with "numbers": a linear network cannot do the cards.
"curved" with 2 hidden layers is already in results/horizon and results/onehot.

Usage:
    python depth_test.py                       # trains what is missing
    python depth_test.py numbers linear 2 0    # one run: questions, network, hidden layers, seed
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

OUT_DIR = "results/depth"
SEEDS = [0, 1, 2]
RUNS = ([("numbers", "linear", L, s) for L in (4, 3, 2) for s in SEEDS]
        + [("numbers", "curved", L, s) for L in (4, 3) for s in SEEDS]
        + [("cards", "curved", L, s) for L in (4, 3) for s in SEEDS])


def run_one(questions, net, n_layers, seed):
    import torch
    import torch.nn as nn
    from data import CardGame
    from train import (BATCH_SIZE, HIDDEN, LR, LR_PATIENCE, MAX_EPOCHS, MIN_DELTA,
                       STEPS_PER_EPOCH, STOP_PATIENCE)

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    game = CardGame(seed=0, horizon=2, boundary="discard")
    labels = game.all_pairs("predict")[2]
    code = game.obs if questions == "cards" else np.eye(game.n_states, dtype=np.float32)
    X = torch.tensor(np.c_[code[labels["state"]], np.eye(game.n_actions, dtype=np.float32)[labels["action"]]])
    Y = torch.tensor(code[labels["next_state"]])
    n_ones = int(Y[0].sum())
    loss_fn = nn.BCEWithLogitsLoss() if questions == "cards" else \
        (lambda logits, y: nn.functional.cross_entropy(logits, y.argmax(1)))

    layers, size = [], X.shape[1]
    for i in range(n_layers):
        layers.append(nn.Linear(size, HIDDEN))
        if net == "curved":
            layers.append(nn.Sigmoid() if i == 0 else nn.Tanh())
        size = HIDDEN
    body, readout = nn.Sequential(*layers), nn.Linear(HIDDEN, Y.shape[1])
    optimizer = torch.optim.RMSprop([*body.parameters(), *readout.parameters()], lr=LR, alpha=0.95, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=LR_PATIENCE, threshold=MIN_DELTA, threshold_mode="abs")

    best, bad = float("inf"), 0
    for epoch in range(1, MAX_EPOCHS + 1):
        for _ in range(STEPS_PER_EPOCH):
            idx = rng.integers(len(X), size=BATCH_SIZE)
            loss = loss_fn(readout(body(X[idx])), Y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            last = body(X)
            logits = readout(last)
            val = loss_fn(logits, Y).item()
            top = torch.zeros_like(Y).scatter_(1, logits.topk(n_ones, dim=1).indices, 1.0)
            acc = (top == Y).all(1).float().mean().item()
        scheduler.step(val)
        best, bad = (val, 0) if val < best - MIN_DELTA else (best, bad + 1)
        if bad >= STOP_PATIENCE:
            break
    np.savez(path(questions, net, n_layers, seed), h2=last.numpy(), final_loss=val, exact_acc=acc,
             epochs=epoch, **labels)
    print(f"{questions} {net} {n_layers} layers seed {seed}: accuracy {acc:.3f}, loss {val:.5f}, {epoch} epochs",
          flush=True)


def path(questions, net, n_layers, seed):
    """The last hidden layer is stored as "h2" in every file, also with more than 2 layers."""
    if net == "curved" and n_layers == 2:
        return (f"results/horizon/predict_A2_discard_seed{seed}.npz" if questions == "cards"
                else f"results/onehot/onehot-ce_A2_seed{seed}.npz")
    return f"{OUT_DIR}/{questions}_{net}_{n_layers}layers_seed{seed}.npz"


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    if len(sys.argv) > 1:
        run_one(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        t0 = time.time()
        todo = [r for r in RUNS if not os.path.exists(path(*r))]
        with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
            list(pool.map(lambda r: subprocess.run([sys.executable, __file__, *map(str, r)], check=True), todo))
        print(f"{len(todo)} runs in {time.time() - t0:.0f}s")
