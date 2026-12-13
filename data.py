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
"""

import numpy as np

ACTION_NAMES = ["stay", "N", "S", "W", "E"]
# (d_row, d_col) for each action; row 0 is the top (north) row
ACTION_DELTAS = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]


class CardGame:
    def __init__(self, grid_size=5, n_cards=40, cards_per_state=5,
                 boundary="wall", seed=0):
        assert boundary in ("wall", "torus")
        self.grid_size = grid_size
        self.n_states = grid_size * grid_size
        self.n_cards = n_cards
        self.cards_per_state = cards_per_state
        self.n_actions = len(ACTION_NAMES)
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
        dr, dc = ACTION_DELTAS[a]
        r2, c2 = row + dr, col + dc
        if self.boundary == "torus":
            r2 %= self.grid_size
            c2 %= self.grid_size
        elif not (0 <= r2 < self.grid_size and 0 <= c2 < self.grid_size):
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
        Every (state, action) pair once: 25 x 5 = 125 rows.
        mode="predict":    target = observation of the NEXT state
        mode="autoencode": target = observation of the CURRENT state
        Returns X (125, 45), Y (125, 40), and a dict of labels for plotting later.
        """
        assert mode in ("predict", "autoencode")
        states = np.repeat(np.arange(self.n_states), self.n_actions)
        actions = np.tile(np.arange(self.n_actions), self.n_states)
        next_states = self.next_state[states, actions]

        X = self.encode_input(states, actions)
        Y = self.obs[next_states] if mode == "predict" else self.obs[states]
        labels = {
            "state": states,
            "action": actions,
            "next_state": next_states,
            # grid coordinates of the next state: we will colour the PCA plot by these
            "next_row": next_states // self.grid_size,
            "next_col": next_states % self.grid_size,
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
              f"boundary = {self.boundary}")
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
    print("\nAll checks passed.")


if __name__ == "__main__":
    self_check()
