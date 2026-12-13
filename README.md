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
