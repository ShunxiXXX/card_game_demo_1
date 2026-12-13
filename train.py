"""
Step 2: train the network on the card game.

Usage:
    python train.py --mode predict
    python train.py --mode autoencode

Network (following the paper): 45 inputs -> 100 sigmoid units -> 100 tanh units -> 40 outputs.
Loss: binary cross-entropy (each of the 40 cards is a yes/no question: "is it in the target hand?").
Optimizer: RMSprop, lr 1e-4, rho 0.95, eps 1e-7.
Learning rate halved after 8 epochs without improvement; stop after 25 epochs without improvement.

Output: results/<mode>_seed<seed>.npz with the hidden activations of all 125 inputs,
which step 3 will plot with PCA.
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn

from data import CardGame

# ---------------- settings ----------------
HIDDEN = 100
LR = 1e-4
BATCH_SIZE = 32
STEPS_PER_EPOCH = 2000          # one "epoch" = 2000 mini-batches sampled from the 125 pairs
MAX_EPOCHS = 300
LR_PATIENCE = 8                 # halve the learning rate after 8 epochs without improvement
STOP_PATIENCE = 25              # stop after 25 epochs without improvement
MIN_DELTA = 5e-5                # what counts as "improvement"


# ---------------- model ----------------
class CardNet(nn.Module):
    def __init__(self, n_in=45, n_hidden=HIDDEN, n_out=40):
        super().__init__()
        self.layer1 = nn.Linear(n_in, n_hidden)
        self.layer2 = nn.Linear(n_hidden, n_hidden)
        self.readout = nn.Linear(n_hidden, n_out)

    def forward(self, x):
        h1 = torch.sigmoid(self.layer1(x))
        h2 = torch.tanh(self.layer2(h1))
        logits = self.readout(h2)
        return logits, h1, h2


# ---------------- helpers (given) ----------------
@torch.no_grad()
def evaluate(model, X, Y, loss_fn):
    """Loss on all 125 pairs, and the fraction where the top-5 predicted cards are exactly the target hand."""
    logits, _, _ = model(X)
    loss = loss_fn(logits, Y).item()
    top5 = logits.topk(5, dim=1).indices
    pred = torch.zeros_like(Y).scatter_(1, top5, 1.0)
    acc = (pred == Y).all(dim=1).float().mean().item()
    return loss, acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["predict", "autoencode"], default="predict")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    game = CardGame(seed=0)                     # same world for every run
    X_np, Y_np, labels = game.all_pairs(args.mode)
    X = torch.tensor(X_np)
    Y = torch.tensor(Y_np)

    model = CardNet()
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=LR, alpha=0.95, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=LR_PATIENCE, threshold=MIN_DELTA, threshold_mode="abs")

    best, bad_epochs = float("inf"), 0
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for _ in range(STEPS_PER_EPOCH):
            idx = rng.integers(len(X), size=BATCH_SIZE)   # sample transitions at random
            xb, yb = X[idx], Y[idx]
            logits, _, _ = model(xb)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss, acc = evaluate(model, X, Y, loss_fn)
        scheduler.step(val_loss)
        if epoch % 5 == 0 or epoch == 1:
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"epoch {epoch:3d}  loss {val_loss:.5f}  exact-hand acc {acc:.3f}  "
                  f"lr {lr_now:.1e}  ({time.time() - t0:.0f}s)")

        if val_loss < best - MIN_DELTA:
            best, bad_epochs = val_loss, 0
        else:
            bad_epochs += 1
            if bad_epochs >= STOP_PATIENCE:
                print(f"early stop at epoch {epoch}")
                break

    # save hidden activations of all 125 inputs for step 3
    with torch.no_grad():
        _, h1, h2 = model(X)
    os.makedirs("results", exist_ok=True)
    path = f"results/{args.mode}_seed{args.seed}.npz"
    np.savez(path, h1=h1.numpy(), h2=h2.numpy(), **labels)
    print(f"final loss {val_loss:.5f}, exact-hand acc {acc:.3f}; saved {path}")


if __name__ == "__main__":
    main()
