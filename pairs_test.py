"""
Is it the horizon, or just the number of questions?

With a longer horizon A the game also has more (cell, action) questions: 105, 165, 205, 225
for A = 1, 2, 3, 4. Here every horizon gets the same number of questions, drawn at random
from its full list. The questions left out are never trained, so they also show whether
the network can answer questions it has never seen.

Task "predict", network seed 0, card deals 0..4 (each deal also gets its own random draw).
The runs with all questions already exist (results/horizon, results/deals).

A longer horizon also has more kinds of actions (5, 9, 13, 17). So there is a second set of
runs where both are equal: 85 questions and 5 actions (stay, up, down, left, right), but in
one world every move is 1 cell ("mix1"), in the others moves down and right are 2 or 3 cells
("mix2", "mix3").

Usage:
    python pairs_test.py                # trains what is missing
    python pairs_test.py 4 105 0        # one run: horizon (or mix1..3), number of questions, deal
"""

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

OUT_DIR = "results/pairs"
DEALS = range(5)
N_ALL = {1: 105, 2: 165, 3: 205, 4: 225}
SETS = [(A, 105) for A in (4, 3, 2)] + [(A, 75) for A in (4, 3, 2, 1)] + [(4, 165)]
MIXES = {"mix1": ["stay", "N1", "S1", "W1", "E1"], "mix2": ["stay", "N1", "S2", "W1", "E2"],
         "mix3": ["stay", "N1", "S3", "W1", "E3"]}
SETS_ALL = SETS + [(m, 85) for m in MIXES]


def path(A, n, deal):
    if A not in MIXES and n == N_ALL[A]:
        return (f"results/horizon/predict_A{A}_discard_seed0.npz" if deal == 0
                else f"results/deals/predict_A{A}_deal{deal}_seed0.npz")
    return f"{OUT_DIR}/predict_A{A}_n{n}_deal{deal}.npz"


def draw_questions(labels, n, rng):
    """n random questions; every cell must appear as a start and as a landing cell, and every action."""
    while True:
        pick = np.sort(rng.choice(len(labels["state"]), n, replace=False))
        if all(len(set(labels[k][pick])) == len(set(labels[k])) for k in ("state", "next_state", "action")):
            return pick


def run_one(A, n, deal):
    import torch
    from data import CardGame
    from train import (BATCH_SIZE, LR, LR_PATIENCE, MAX_EPOCHS, MIN_DELTA, STEPS_PER_EPOCH,
                       STOP_PATIENCE, CardNet, evaluate)

    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    if A in MIXES:                       # take the 5 wanted actions from the A = 3 world
        game = CardGame(seed=deal, horizon=3, boundary="discard")
        X_np, Y_np, labels = game.all_pairs("predict")
        wanted = [game.action_names.index(a) for a in MIXES[A]]
        keep = np.isin(labels["action"], wanted)
        X_np = X_np[keep][:, [*range(game.n_cards), *(game.n_cards + a for a in wanted)]]
        Y_np = Y_np[keep]
        labels = {k: v[keep] if np.ndim(v) else v for k, v in labels.items()}
    else:
        X_np, Y_np, labels = CardGame(seed=deal, horizon=A, boundary="discard").all_pairs("predict")
    pick = draw_questions(labels, n, np.random.default_rng(1000 + deal))
    X_all, Y_all = torch.tensor(X_np), torch.tensor(Y_np)
    X, Y = X_all[pick], Y_all[pick]

    # from here on the same as train.py, only with the drawn questions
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
        logits, h1, h2 = model(X_all)
    top = torch.zeros_like(Y_all).scatter_(1, logits.topk(5, dim=1).indices, 1.0)
    trained = np.isin(np.arange(len(X_all)), pick)
    np.savez(path(A, n, deal), h1=h1.numpy(), h2=h2.numpy(), trained=trained, final_loss=val, exact_acc=acc,
             correct=(top == Y_all).all(1).numpy(), cards_right=(top * Y_all).sum(1).numpy(), **labels)
    print(f"A={A} n={n} deal {deal}: trained questions right {acc:.3f}, {epoch} epochs", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    if len(sys.argv) > 1:
        A = sys.argv[1] if sys.argv[1] in MIXES else int(sys.argv[1])
        run_one(A, int(sys.argv[2]), int(sys.argv[3]))
    else:
        t0 = time.time()
        todo = [(A, n, d) for A, n in SETS_ALL for d in DEALS if not os.path.exists(path(A, n, d))]
        with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
            list(pool.map(lambda r: subprocess.run([sys.executable, __file__, *map(str, r)], check=True), todo))
        print(f"{len(todo)} runs in {time.time() - t0:.0f}s")
