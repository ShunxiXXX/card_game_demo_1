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

Each small dot is one (state, action) pair. Each big dot is the mean of all small dots with the same answer cell, and the thin coloured lines show which small dots belong to it. The grey lines join neighbouring cells of the grid.

Both networks get every hand right (100% exact-hand accuracy). Only the predictive network organises its hidden layer like the grid:

| objective | linear R² of grid (row, col) from the top-2 PCs of the hidden layer |
|---|---|
| predict | 0.83, 0.74 (seed 0); 0.84, 0.84 (seed 1) |
| autoencode | 0.03, 0.12 (seed 0); 0.04, 0.13 (seed 1) |

In these runs the map only appears with prediction; the autoencoder solves its own task perfectly without one. A possible reason: taking a step north from one state and staying put in the state to its north lead to the same next hand, so it is convenient if "north" is roughly the same shift in hidden space everywhere. Repeated over the whole grid, this is the paper's argument (w_{s'} - w_s = w_N - w_stay) for why a lattice appears.

## Extension: a longer prediction horizon

Ratzon & Barak (*Prediction horizon shapes representations in predictive learning*, arXiv 2511.09290) argue that how far ahead a network predicts is an important, often hidden, part of the objective: with a longer horizon, the network's implicit biases pull its hidden layer onto the task's latent geometry. Their main setting is a 1-D corridor with one-hot states, where the horizon A is the largest action ±A. I wanted to see whether the same thing happens in the card game, where observations are overlapping 5-card hands instead of one-hot states, and the network is the nonlinear one above.

Following their setup, horizon A here means an action can jump 1, ..., A cells north, south, west or east, or stay (4A + 1 actions); A = 1 is the original game. As in their paper, (state, action) pairs that would leave the 5 x 5 grid are dropped instead of hitting a wall. Same network and same training as above.

**Short answer: the map does get cleaner from A = 1 to A = 2, but in this game that seems to come mostly from having more training pairs, not from the longer horizon itself.**

![horizon sweep](results/horizon_sweep.png)

(Top: dots and lines as in the first figure.)

| objective | A | training pairs | R² of grid from top-2 PCs, h2 | participation ratio (PR), h2 |
|---|---|---|---|---|
| predict | 1 | 105 | 0.82 ± 0.08 | 10.1 ± 2.1 |
| predict | 2 | 165 | 0.96 ± 0.01 | 8.3 ± 1.1 |
| predict | 3 | 205 | 0.94 ± 0.04 | 8.6 ± 1.4 |
| predict | 4 | 225 | 0.94 ± 0.03 | 8.6 ± 1.5 |
| autoencode | 1-4 | | 0.04-0.08 | 11.5-11.9 |

(Mean ± std over 5 random deals of the cards, one network seed each. All networks get every trained hand right. `results/horizon_sweep.md` also has h1 and the runs with 5 seeds on one deal.)

R² goes up from A = 1 to A = 2 in all 5 deals. After that it stays high on average, but one deal drops from 0.96 to 0.86 at A = 3.

### Is it the horizon, or the number of training pairs?

![number of pairs](results/pairs.png)

A larger A also means more (state, action) pairs. When every horizon is trained on 105 randomly chosen pairs, the order turns around (R² over 5 deals):

| trained on | A = 1 | A = 2 | A = 3 | A = 4 |
|---|---|---|---|---|
| all pairs | 0.82 | 0.96 | 0.94 | 0.94 |
| 105 pairs | 0.82 | 0.73 | 0.65 | 0.53 |

- For every horizon, more pairs give a cleaner map (left panel).
- A larger A also has more kinds of actions, so with 105 pairs each one is seen less often. The next section keeps the number of actions the same too.
- With 105 pairs at A = 2, 3 or 4, the networks get only 1 of the 1400 left-out pairs (5 deals together) completely right. The map does not let them answer new questions here.
- With few pairs the position is not gone, only less dominant: from the top 10 PCs, R² is 0.86-0.90 for every horizon (shuffled cells: 0.31-0.37).

This does not contradict Ratzon & Barak. They point out themselves that the number of samples grows with A, and that this makes memorising harder. The results here are about the card game, not about their setting.

### Longer jumps, with the same number of pairs and actions

![longer jumps](results/jumps.png)

Another way to control for the number of pairs, suggested by Omri Barak: compare jumps of 1, 2, 3 cells with jumps of 1, 3, 5 cells. Both worlds have the same number of actions (13) and are trained on the same number of pairs, but the second one reaches further. A jump of 5 does not fit in the 5 x 5 grid, so I used an 8 x 8 and a 10 x 10 grid. Each grey line in the figure is one deal of the cards, and the blue line is the average of the 5 deals.

| grid | jumps | training pairs | R², top-2 PCs | R², top-10 PCs |
|---|---|---|---|---|
| 8 x 8 | 1, 2, 3 | 544 | 0.52 | 0.65 |
| 8 x 8 | 1, 3, 5 | 544 | 0.54 | 0.73 |
| 10 x 10 | 1, 2, 3 | 940 | 0.09 | 0.29 |
| 10 x 10 | 1, 3, 5 | 940 | 0.13 | 0.39 |

(Mean over 5 deals, one network seed each. All networks get every trained hand right. With shuffled cells, the top 10 PCs give 0.02-0.07.)

- In the top 2 PCs, longer jumps do not give a clearly better map. On both grids R² goes up in 3 deals and down in 2, and on the 10 x 10 grid there is almost no map in these two PCs.
- With the top 10 PCs, longer jumps are better in all 5 deals on both grids. The two worlds do not have exactly the same questions, so I also checked only the ones they share (stay, and jumps of 1 and 3 cells). The gain is smaller but still there in all 5 deals: 0.65 to 0.70 on the 8 x 8 grid, and 0.29 to 0.35 on the 10 x 10 grid.
- A smaller version on the 5 x 5 grid (jumps 1, 2 or 1, 3 or 1, 4; 125 pairs each) shows no gain from longer jumps, with 2 PCs (0.88, 0.77, 0.82) or with 10 (0.94, 0.93, 0.91).

So on the larger grids, reaching further does seem to add some information about the position, but not in the two main directions.

### Are two PCs enough?

![more PCs](results/more_pcs_A2.png)

- At A = 2, the top 2 PCs hold 47% of the variance (mean over 5 network seeds, one deal of the cards).
- They are enough to find the grid: R² is 0.96 with 2 PCs and 0.97 with 10. The dotted lines show the same with the cells shuffled.
- So two PCs are enough for the map on the 5 x 5 grid, but they do not describe the whole hidden layer.

### Can the R² be trusted?

![check of R²](results/check_r2.png)

- Hiding one cell at a time from the readout and then guessing its position gives almost the same R² (0.95 instead of 0.96 at A = 2).
- Giving the 25 cells random positions gives about 0.08 on average, and at most 0.38 (1000 tries for each horizon).
- A new deal of the cards changes R² much more than a new network seed does (std 0.08 against 0.02 at A = 1). An earlier version of this README only showed the spread over seeds, which was too optimistic.

### Why is PR about 8 and not 2?

![why PR](results/why_pr.png)

PR would be 2 if the hidden layer held only a flat map. Changing the game step by step at A = 2 (deal 0, 3 seeds, 2 hidden layers) brings it there:

| | PR | R² |
|---|---|---|
| card hands (the game above) | 7.9 | 0.96 |
| one-hot states instead of hands | 4.7 | 0.97 |
| + softmax cross-entropy | 3.6 | 0.97 |
| + no nonlinearity | 2.0 | 1.00 |

So the map is there, but the network also keeps other things, a large part of them because of the random hands. The size of each step may depend on the order of the changes. A low PR alone does not mean a good map: linear networks with 3 or 4 hidden layers also have PR near 2, but R² is only 0.74 and 0.91.

### What I do not know yet

- Whether the number of pairs also explains the effect in the 1-D one-hot setting of the paper.
- Why longer jumps help on the larger grids with 10 PCs, but not clearly with 2.
- Why the map is so much weaker on the 10 x 10 grid. The network has the same size there, and there are still only 40 cards, so more things change than the size of the world.
- How the full horizon sweep looks on a larger grid. In the paper, the horizon that is needed grows with the size of the world; with a side of 5, even A = 1 is already a fifth of the world. On the larger grids I have only compared the two sets of jumps above.
- Why the cell averages of some later PCs differ between odd and even rows or columns for A = 2 (in all 5 deals), but not for A = 1.

### Run the extension

```
python sweep_horizon.py            # A = 1..4, 5 seeds, both objectives (40 runs, ~15 min with 8 parallel jobs)
python deal_test.py                # the same with 4 new deals of the cards (32 runs)
python plot_horizon.py             # results/horizon_sweep.png and .md
python check_r2.py                 # results/check_r2.png
python more_pcs.py                 # results/more_pcs_A2.png

python pairs_test.py               # equal numbers of pairs (55 runs)
python check_pairs.py              # results/pairs.png

python jumps_test.py               # longer jumps, equal pairs and actions (35 runs)
python plot_jumps.py               # results/jumps.png

python onehot_test.py              # one-hot states, softmax loss (60 runs)
python depth_test.py               # linear and deeper networks (21 runs)
python why_pr.py                   # results/why_pr.png
```

The saved activations are in `results/`, so the figures can be redrawn without training.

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
- `deal_test.py`, `check_r2.py`, `more_pcs.py`: new deals of the cards, and checks of the R²
- `pairs_test.py`, `check_pairs.py`: the horizon with equal numbers of training pairs
- `jumps_test.py`, `plot_jumps.py`: longer jumps with equal numbers of pairs and actions
- `onehot_test.py`, `depth_test.py`, `why_pr.py`: what sets the participation ratio
