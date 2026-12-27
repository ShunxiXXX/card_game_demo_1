"""
Does the result depend on the particular deal of the cards?

The 5 seeds of sweep_horizon.py all use the same deal (deal 0): only the starting weights
and the order of the questions differ. Here the 25 cells get new random hands (deals 1..4),
with network seed 0.

Usage:
    python deal_test.py             # trains what is missing
Then:
    python check_r2.py
"""

import itertools
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

DEALS = [1, 2, 3, 4]
OUT_DIR = "results/deals"


def run_one(mode, A, deal):
    out = f"{OUT_DIR}/{mode}_A{A}_deal{deal}_seed0.npz"
    if os.path.exists(out):
        return f"skip {out} (exists)"
    t0 = time.time()
    with open(f"{OUT_DIR}/logs/{mode}_A{A}_deal{deal}.log", "w") as f:
        subprocess.run([sys.executable, "train.py", "--mode", mode, "--horizon", str(A), "--boundary", "discard",
                        "--seed", "0", "--deal", str(deal), "--threads", "1", "--out", out],
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    return f"done {out} ({time.time() - t0:.0f}s)"


if __name__ == "__main__":
    os.makedirs(f"{OUT_DIR}/logs", exist_ok=True)
    runs = list(itertools.product(["predict", "autoencode"], [4, 3, 2, 1], DEALS))
    with ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 2)) as pool:
        for msg in pool.map(lambda r: run_one(*r), runs):
            print(msg, flush=True)
