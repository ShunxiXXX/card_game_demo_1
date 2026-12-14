"""
Step 4 (extension): train the card-game network for several prediction horizons.

Prediction horizon A (as in Ratzon & Barak, arXiv 2511.09290) = the longest jump one
action can make. A = 1 is the original card game (stay, N, S, W, E). With A = 3 the
agent can also jump 2 or 3 cells in one step. Pairs that would leave the 5 x 5 grid
are dropped (boundary = "discard", as in their paper).

Runs train.py in parallel processes, for both objectives and several seeds.

Usage:
    python sweep_horizon.py                       # A = 1..4, seeds 0..4, both objectives
    python sweep_horizon.py --seeds 0 1 --jobs 4
Then:
    python plot_horizon.py
"""

import argparse
import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor


def run_one(mode, A, seed, boundary):
    out = f"results/horizon/{mode}_A{A}_{boundary}_seed{seed}.npz"
    if os.path.exists(out):
        return f"skip {out} (exists)"
    os.makedirs("results/horizon/logs", exist_ok=True)
    log = f"results/horizon/logs/{mode}_A{A}_{boundary}_seed{seed}.log"
    t0 = time.time()
    with open(log, "w") as f:
        subprocess.run([sys.executable, "train.py", "--mode", mode, "--horizon", str(A),
                        "--boundary", boundary, "--seed", str(seed), "--threads", "2",
                        "--out", out], stdout=f, stderr=subprocess.STDOUT, check=True)
    return f"done {out} ({time.time() - t0:.0f}s)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--modes", nargs="+", default=["predict", "autoencode"])
    parser.add_argument("--boundary", default="discard")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    runs = list(itertools.product(args.modes, args.horizons, args.seeds))
    print(f"{len(runs)} runs, {args.jobs} at a time")
    with ThreadPoolExecutor(args.jobs) as pool:
        futures = [pool.submit(run_one, m, A, s, args.boundary) for m, A, s in runs]
        for fut in futures:
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
