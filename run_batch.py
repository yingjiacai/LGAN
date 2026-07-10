#!/usr/bin/env python3
"""Control script — edit the lists below to choose which experiments to run.

Always skips completed experiments (.complete marker), so it's safe to re-run
after interruption or to add new experiments to the list.
"""

from run_experiments import run_batch

# ──────────────────────────────────────────────
# Edit here
# ──────────────────────────────────────────────

EXPERIMENTS = [
    #"Breakthrough_Masked_DQN",
    #"Breakthrough_Unmasked_DQN",
    #"Breakthrough_LGAN_DQN_512_4_24_mean",
    #"Breakthrough_LGAN_A2C_512_4_24_mean",
    #"Breakthrough_LGAN_DQN_512_2_24_mean",
    #"Breakthrough_LGAN_DQN_512_1_24_mean",
    #"Breakthrough_CNN_DQN",
    #"Breakthrough_CNN_A2C",
    "Othello_LGAN_DQN_512_4_24_mean",
    "Othello_CNN_DQN",
    "Othello_CNN_A2C",
    "Othello_LGAN_A2C_512_4_24_mean",
    "Othello_Unmasked_DQN",
    "Othello_Masked_DQN",
    "Othello_MLP_A2C",
]

SEEDS = [0, 1, 2]
MODE = "default"          # "default" for Breakthrough, "ttt" for TicTacToe

# ──────────────────────────────────────────────

if __name__ == "__main__":
    run_batch(EXPERIMENTS, SEEDS, MODE)
