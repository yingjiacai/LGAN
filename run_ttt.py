#!/usr/bin/env python3
"""Control script for TicTacToe experiments — edit the list to choose what to run.

Always skips completed experiments (.complete marker).
"""

from run_experiments import run_batch

# ──────────────────────────────────────────────
# Edit here
# ──────────────────────────────────────────────

EXPERIMENTS = [
    "TTT_LGAN_DQN_24_mean",
]

SEEDS = [0]

MODE = "ttt"

# ──────────────────────────────────────────────

if __name__ == "__main__":
    run_batch(EXPERIMENTS, SEEDS, MODE)
