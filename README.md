# Predictive learning extracts a map: a small reimplementation of the card-game example

A small PyTorch reimplementation of the card-game example in

> S. Recanatesi, M. Farrell, G. Lajoie, S. Deneve, M. Rigotti, E. Shea-Brown.
> *Predictive learning as a network mechanism for extracting low-dimensional latent space representations.*
> Nature Communications 12, 1417 (2021).

## The task

- 25 hidden states on a 5 x 5 grid. The network never sees the grid.
- Each state has a "hand" of 5 cards from a 40-card deck. Cards are reused across states, so one card does not tell you where you are.
- 5 actions: stay, north, south, west, east (moving into the edge leaves you in place).
- Input: the current hand (40-dim multi-hot) plus the action (one-hot), 45 numbers in all.
- Two training objectives on the same network (45 -> 100 sigmoid -> 100 tanh -> 40), with binary cross-entropy:
  - **predict**: output the hand of the *next* state;
  - **autoencode** (control): output the hand of the *current* state.

## Result

![lattice](results/lattice_h2_seed0.png)

Both networks get every hand right (100% exact-hand accuracy). Only the predictive network organises its hidden layer like the grid:

| objective | linear R² of grid (row, col) from the top-2 PCs of the hidden layer |
|---|---|
| predict | 0.83, 0.74 (seed 0); 0.84, 0.84 (seed 1) |
| autoencode | 0.03, 0.12 (seed 0); 0.04, 0.13 (seed 1) |

The task does not need a map: the autoencoder solves its task perfectly without one. Prediction is what forces it. Taking a step north from one state and staying put in the state to its north lead to the same next hand, so "north" ends up as roughly the same shift in hidden space everywhere. Repeated over the whole grid, this gives the paper's argument (w_{s'} - w_s = w_N - w_stay) for why a lattice appears.

## Extension: a longer prediction horizon

Ratzon & Barak (*Prediction horizon shapes representations in predictive learning*, arXiv 2511.09290) argue that how far ahead a network predicts is an important, often hidden, part of the objective: with a longer horizon, the network's implicit biases pull its hidden layer onto the task's latent geometry. Their main setting is a 1-D corridor with one-hot states, where the horizon A is the largest action ±A. I wanted to see whether the same thing happens in the card game, where observations are overlapping 5-card hands instead of one-hot states, and the network is the nonlinear one above.

Following their setup, horizon A here means an action can jump 1, ..., A cells north, south, west or east, or stay (4A + 1 actions); A = 1 is the original game. As in their paper, (state, action) pairs that would leave the 5 x 5 grid are dropped instead of hitting a wall. Same hands, same network and same training as above; 5 seeds per setting.

![horizon sweep](results/horizon_sweep.png)

| objective | A | actions | R² of grid from top-2 PCs, h2 | participation ratio, h2 |
|---|---|---|---|---|
| predict | 1 | 5 | 0.85 ± 0.02 | 9.6 ± 0.7 |
| predict | 2 | 9 | 0.96 ± 0.00 | 7.9 ± 0.4 |
| predict | 3 | 13 | 0.96 ± 0.01 | 8.1 ± 0.7 |
| predict | 4 | 17 | 0.96 ± 0.01 | 8.1 ± 0.5 |
| autoencode | 1-4 | | 0.04-0.07 | 11.7-11.9 |

(mean ± std over 5 seeds; the full table with h1 is in `results/horizon_sweep.md`. All networks get every hand right.)

What I see:

- Going from A = 1 to A = 2 makes the map clearly cleaner (R² 0.85 -> 0.96, with less spread across seeds) and the last hidden layer lower-dimensional (PR 9.6 -> 7.9). This is the direction their paper predicts.
- After A = 2 nothing changes much. In their 1-D one-hot corridor, the horizon needed to collapse the representation grows with the size of the world (around S/2). With a side of 5 that would be 2 to 3, so saturating at A = 2 is roughly in line with it, but a single grid size cannot test the scaling.
- The representation never collapses to 2 dimensions: PR stays around 8, even though the top 2 PCs hold an almost perfect grid. The grid sits in a few dominant directions, while the other directions still carry some variance.
- The autoencoder control does not change with A, as expected (its target does not depend on the action).

Caveats: a larger A also means more training pairs (105, 165, 205, 225), so "longer horizon" and "more distinct transitions" are mixed together here. The first hidden layer (h1) follows the same trend but is noisier (see the table).

Run it:

```
python sweep_horizon.py            # 40 runs (A = 1..4, 5 seeds, both objectives), ~15 min with 8 parallel jobs
python plot_horizon.py             # saves results/horizon_sweep.png and results/horizon_sweep.md
```

## Run it

```
pip install -r requirements.txt
python data.py                     # prints the world and runs sanity checks
python train.py --mode predict     # about 2-4 min on a CPU
python train.py --mode autoencode
python plot.py                     # saves results/lattice_h2_seed0.png
python plot.py --layer h1          # same for the first hidden layer
```

## Choices that differ from, or are not specified in, the paper

- The observation is the whole 5-card hand (multi-hot). We read this from the paper's "125 input pairs" (25 states x 5 actions) and its binary cross-entropy loss.
- Walls at the grid edge (the paper does not say how edges are handled). A torus option is in `data.py`.
- Training samples random (state, action) pairs instead of a fixed set of 10^6 transitions; the optimiser settings (RMSprop, lr 1e-4, halving the learning rate on plateaus, early stopping) follow the paper.

## Files

- `data.py`: the card-game world and datasets
- `train.py`: the network and training loop; saves hidden activations to `results/`
- `plot.py`: PCA of the hidden layer, lattice figure, R² and participation ratio
- `sweep_horizon.py`: trains the networks for several prediction horizons (in parallel)
- `plot_horizon.py`: the horizon figure and table
