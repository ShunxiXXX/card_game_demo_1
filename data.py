"""
Step 1: data for the card-game example in
Recanatesi et al., "Predictive learning as a network mechanism for extracting
low-dimensional latent space representations", Nature Communications 2021.

Setup (following the paper):
- A 5 x 5 grid of hidden states (25 states). The network never sees the grid.
- A deck of 40 cards. Each state gets a "hand" of 5 different cards.
  Cards are reused across states, so a single card does not tell you where you are.
- 5 actions: stay, north, south, west, east.
- Observation = the hand of the current state, as a 40-dim multi-hot vector (five 1s).
- Input  = [observation (40), one-hot action (5)]  -> 45 numbers.
- Target = next observation (predictive) or current observation (autoencoding control).

Our reading of the paper: "125 input pairs" = 25 states x 5 actions, and the loss is
binary cross-entropy, so we take the observation to be the whole 5-card hand
(multi-hot), not a single card.

Our own choice (not specified in the paper): moving into the edge of the grid
leaves the agent where it is ("wall"). A "torus" option (wrap around) is also given.

Extension (prediction horizon, after Ratzon & Barak, "Prediction horizon shapes
representations in predictive learning", arXiv 2511.09290): with horizon A the agent
may jump 1..A cells in one of the four directions (plus "stay"), so there are 4A + 1
actions. A = 1 is the original card game. Their paper drops (state, action) pairs that
would leave the world; boundary="discard" does the same here.
"""

import numpy as np

DIRECTIONS = [("N", (-1, 0)), ("S", (1, 0)), ("W", (0, -1)), ("E", (0, 1))]


def make_actions(horizon=1):
    """stay, then N1 S1 W1 E1, N2 S2 W2 E2, ... up to distance `horizon`.
    For horizon = 1 the names are stay, N, S, W, E (the original card game)."""
    names, deltas = ["stay"], [(0, 0)]
    for d in range(1, horizon + 1):
        for name, (dr, dc) in DIRECTIONS:
            names.append(name if horizon == 1 else f"{name}{d}")
            deltas.append((d * dr, d * dc))
    return names, deltas


# kept for backward compatibility (horizon = 1)
ACTION_NAMES, ACTION_DELTAS = make_actions(1)


class CardGame:
    def __init__(self, grid_size=5, n_cards=40, cards_per_state=5,
                 boundary="wall", seed=0, horizon=1):
        assert boundary in ("wall", "torus", "discard")
        assert 1 <= horizon < grid_size
        self.grid_size = grid_size
        self.n_states = grid_size * grid_size
        self.n_cards = n_cards
        self.cards_per_state = cards_per_state
        self.horizon = horizon
        self.action_names, self.action_deltas = make_actions(horizon)
        self.n_actions = len(self.action_names)
        self.boundary = boundary
        self.rng = np.random.default_rng(seed)

        self.hands = self._deal_hands()            # (n_states, cards_per_state) card ids
        self.obs = self._hands_to_multihot()       # (n_states, n_cards) 0/1 matrix
        self.next_state = self._build_transitions()  # (n_states, n_actions) state ids

    # ---------- building the world ----------

    def _deal_hands(self):
        """Give each state 5 different cards; make sure no two states share the same hand."""
        while True:
            hands = np.stack([
                np.sort(self.rng.choice(self.n_cards, self.cards_per_state, replace=False))
                for _ in range(self.n_states)
            ])
            if len({tuple(h) for h in hands}) == self.n_states:   # all hands distinct
                return hands

    def _hands_to_multihot(self):
        obs = np.zeros((self.n_states, self.n_cards), dtype=np.float32)
        for s, hand in enumerate(self.hands):
            obs[s, hand] = 1.0
        return obs

    def coords(self, s):
        """State id -> (row, col) on the grid."""
        return divmod(int(s), self.grid_size)

    def state_id(self, row, col):
        return row * self.grid_size + col

    def _move(self, s, a):
        row, col = self.coords(s)
        dr, dc = self.action_deltas[a]
        r2, c2 = row + dr, col + dc
        if self.boundary == "torus":
            r2 %= self.grid_size
            c2 %= self.grid_size
        elif not (0 <= r2 < self.grid_size and 0 <= c2 < self.grid_size):
            if self.boundary == "discard":
                return -1                          # leaves the world: pair is dropped
            r2, c2 = row, col                      # bumped into the wall: stay
        return self.state_id(r2, c2)

    def _build_transitions(self):
        T = np.zeros((self.n_states, self.n_actions), dtype=np.int64)
        for s in range(self.n_states):
            for a in range(self.n_actions):
                T[s, a] = self._move(s, a)
        return T

    # ---------- datasets ----------

    def encode_input(self, states, actions):
        """[multi-hot observation, one-hot action] for arrays of states and actions."""
        states = np.asarray(states)
        actions = np.asarray(actions)
        a_onehot = np.eye(self.n_actions, dtype=np.float32)[actions]
        return np.concatenate([self.obs[states], a_onehot], axis=1)

    def all_pairs(self, mode="predict"):
        """
        Every (state, action) pair once: 25 x 5 = 125 rows for the original game
        (fewer with boundary="discard", more with a larger horizon).
        mode="predict":    target = observation of the NEXT state
        mode="autoencode": target = observation of the CURRENT state
        Returns X (n_pairs, n_cards + n_actions), Y (n_pairs, n_cards), and a dict of
        labels for plotting later.
        """
        assert mode in ("predict", "autoencode")
        states = np.repeat(np.arange(self.n_states), self.n_actions)
        actions = np.tile(np.arange(self.n_actions), self.n_states)
        next_states = self.next_state[states, actions]
        keep = next_states >= 0                    # only matters for boundary="discard"
        states, actions, next_states = states[keep], actions[keep], next_states[keep]

        X = self.encode_input(states, actions)
        Y = self.obs[next_states] if mode == "predict" else self.obs[states]
        labels = {
            "state": states,
            "action": actions,
            "next_state": next_states,
            # grid coordinates of the next state: we will colour the PCA plot by these
            "next_row": next_states // self.grid_size,
            "next_col": next_states % self.grid_size,
            "grid_size": self.grid_size,
            "horizon": self.horizon,
        }
        return X, Y, labels

    def random_walk(self, T, start=None):
        """
        A random walk of length T (for later extensions, e.g. predicting 2 steps ahead
        or training an RNN/transformer on sequences).
        Returns states (T+1,), actions (T,).
        """
        s = self.rng.integers(self.n_states) if start is None else start
        states = [s]
        actions = self.rng.integers(self.n_actions, size=T)
        for a in actions:
            s = self.next_state[s, a]
            states.append(s)
        return np.array(states), actions

    # ---------- printing ----------

    def describe(self):
        print(f"Grid {self.grid_size}x{self.grid_size} = {self.n_states} states, "
              f"{self.n_cards} cards, {self.cards_per_state} cards per state, "
              f"boundary = {self.boundary}, horizon = {self.horizon} "
              f"({self.n_actions} actions)")
        print("\nHands on the grid (row 0 = north):")
        for r in range(self.grid_size):
            row = [" ".join(f"{c:2d}" for c in self.hands[self.state_id(r, c)])
                   for c in range(self.grid_size)]
            print("  " + " | ".join(row))
        counts = self.obs.sum(axis=0)
        print(f"\nEach card appears in {counts.min():.0f} to {counts.max():.0f} states "
              f"(mean {counts.mean():.2f}), so one card alone does not identify the state.")


def self_check(seed=0):
    game = CardGame(seed=seed)
    game.describe()

    for mode in ("predict", "autoencode"):
        X, Y, labels = game.all_pairs(mode)
        print(f"\n[{mode}] X shape {X.shape}, Y shape {Y.shape}")
        assert X.shape == (125, 45) and Y.shape == (125, 40)
        assert np.all(X[:, :40].sum(1) == 5) and np.all(X[:, 40:].sum(1) == 1)
        assert np.all(Y.sum(1) == 5)

    # check a few transitions by hand
    X, Y, labels = game.all_pairs("predict")
    print("\nSome transitions (state (row,col) --action--> next state):")
    for i in [0, 1, 2, 3, 4, 62, 124]:
        s, a, s2 = labels["state"][i], labels["action"][i], labels["next_state"][i]
        print(f"  {game.coords(s)} --{ACTION_NAMES[a]:>4}--> {game.coords(s2)}")
        assert np.array_equal(Y[i], game.obs[s2])

    # the key fact the network can exploit: "north" is the same move everywhere
    # (away from the walls), so (s, N) and (north-of-s, stay) need the same prediction
    s = game.state_id(2, 2)
    north = game.state_id(1, 2)
    assert game.next_state[s, 1] == game.next_state[north, 0] == north
    print("\n(2,2) --N--> and (1,2) --stay--> lead to the same state, so they need the same prediction.")

    states, actions = game.random_walk(10)
    print("\nRandom walk:", [game.coords(s) for s in states])

    # prediction-horizon worlds: A = 1 with "discard" drops the 20 wall bumps;
    # larger A adds longer jumps, and every kept pair lands where it should
    for A in range(1, game.grid_size):
        g = CardGame(seed=seed, horizon=A, boundary="discard")
        X, Y, labels = g.all_pairs("predict")
        assert X.shape[1] == g.n_cards + 4 * A + 1
        for s, a, s2 in zip(labels["state"], labels["action"], labels["next_state"]):
            (r, c), (dr, dc) = g.coords(s), g.action_deltas[a]
            assert g.coords(s2) == (r + dr, c + dc)
        assert np.array_equal(g.obs, game.obs)      # same hands for every horizon
        print(f"horizon {A}: {g.n_actions:2d} actions, {len(X):3d} valid (state, action) pairs")
    print("\nAll checks passed.")


if __name__ == "__main__":
    self_check()
