# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

LGAN4 — **Legal-Game Action Network** for reinforcement learning in board games. The core contribution is an attention-based architecture (LGAN) that computes cross-attention between legal actions (queries) and board-state features (keys/values), replacing the standard MLP/CNN value heads. Supports DQN and A2C agent variants. Currently supports Breakthrough, Othello, and Tic-Tac-Toe. Built on OpenSpiel with PyTorch.

## Setup (first time on a new machine)

```bash
# Check system dependencies only (no install)
bash setup.sh --check-only

# Full setup: check deps, create venv, install packages + OpenSpiel
bash setup.sh

# Activate the venv
source venv/bin/activate
```

System prerequisites for OpenSpiel: `cmake`, `g++`, `python3-dev` (or `python3-devel`).

## Commands

```bash
# Run a single self-play experiment (reads experiment_setting.json)
python train.py --name <exp_name> --seed <N>
# e.g. python train.py --name Breakthrough_LGAN_DQN_512_4_24_mean --seed 0

# TicTacToe mode — trains against a random opponent, outputs attention heatmaps
python train.py --name TTT_LGAN_DQN_24_mean --seed 0 --mode ttt

# Batch run — edit EXPERIMENTS list at the top of run_batch.py, then:
python run_batch.py

# TTT batch — edit EXPERIMENTS list at the top of run_ttt.py, then:
python run_ttt.py
```

## Architecture

### LGAN — the core model

**`LegalAttentionNet`** (`src/models.py`) — the unified LGAN attention model. Supports both DQN mode (`critic=False`, outputs Q-values) and A2C mode (`critic=True`, outputs logits + state_value). Outputs via `log(relu(attention_output) + ε)`. The log-softmax style means illegal actions naturally get `-inf`.

How it works internally:
1. **Q (queries)**: each legal action gets an embedding (`nn.Embedding`), zeroed out if illegal via the prepended legal mask
2. **K (keys)**: board-state features concatenated with sinusoidal positional encodings, projected through `k_proj`
3. **Attention**: scaled dot-product `Q @ K^T / sqrt(d_model)`, yielding per-head scores `(B, H, A, S)`
4. **Aggregation**: scores are transposed to `(B, A, S, H)`, then `head_mlp(relu(scores))` or `mean(scores)` collapses the head dimension → `(B, A, S)`
5. **Value (V)**: raw state features (no projection), weighted by attention → `(B, A)`

Positional encodings:
- `num_layers=1` → 1D sin/cos PE across the flat state vector
- `num_layers>1` → 3D sin/cos PE — layer index + 2D grid position (for Chess's 3-layer board representation)

### Agent hierarchy

```
DQNAgent (base: replay buffer, DDQN, epsilon-greedy)
├── Unmasked_DQNAgent  — MLP, ignores legal mask in next-action selection
├── Masked_DQNAgent    — MLP, applies legal mask to next-action Q-values
│   ├── ResNetDQNAgent — ResNet CNN (for grid games)
│   └── CNNDQNAgent    — CNNNet (for grid games)
└── LGAN_DQNAgent      — LegalAttentionNet ★

PGAgent (base: trajectory buffer, GAE, PPO-style learn)
├── A2CAgent           — ActorCriticNet (MLP)
│   ├── CNNA2CAgent    — CNNActorCriticNet
│   └── ResNetA2CAgent — ResNetActorCriticNet
└── LGAN_A2CAgent      — LegalAttentionNet (critic=True) ★
```

All model classes live in `src/models.py`. Agent classes import models from there.
Agent creation is centralized in `src/agent_factory.py` (`create_agent()`).

### State representation

Every agent prepends a **legal-action mask** `(num_actions,)` to the raw OpenSpiel observation tensor `(state_dim,)`, producing a `(num_actions + state_dim,)` vector. MLP-based agents strip the mask before the network (`state[:, self.num_actions:]`). LGAN agents keep the full concatenated state — the mask zeros out illegal action embeddings in the attention.

### Training loop (`train.py`)

1. Self-play: two copies of the same agent play each other (`simulate()` in `src/experiments.py`)
2. After each round, both player models are saved and evaluated against **MCTS** via in-process Ray tasks (`_eval_one_seed` in `train.py`)
3. Each Ray task creates a `RootParallelMCTSAgent` (from `src/paralledized_MCTS.py`) and plays N games; results are aggregated and written to `result.csv`
4. MCTS evaluation parallelism is controlled by `mcts_parallel_jobs`, `mcts_workers_per_seed`, and `mcts_simulations` in `experiment_setting.json`

### Key files

| File | Purpose |
|---|---|
| `train.py` | Entry point: self-play training + MCTS evaluation orchestration |
| `experiment_setting.json` | Named experiment definitions (game, agent type, hyperparams) |
| `run_batch.py` / `run_ttt.py` | Control scripts — edit the EXPERIMENTS list at top, then run |
| `run_experiments.py` | Runner module — provides `run_batch()` (no CLI args) |
| `README.md` | Project documentation (setup, experiments, architecture summary) |
| `setup.sh` | Idempotent environment setup (venv, packages, OpenSpiel) |
| `requirements.txt` | Python dependencies (OpenSpiel excluded — handled by setup.sh) |
| `src/models.py` | All nn.Module classes (LegalAttentionNet, CNNNet, MLP, ResNet, etc.) + PE builders |
| `src/DQNAgents.py` | DQN agent variants (RL logic only, models imported from `models.py`) |
| `src/A2CAgents.py` | A2C/PPO agent variants (RL logic only, models imported from `models.py`) |
| `src/agent_factory.py` | Centralized `create_agent()` factory for DQN + A2C agent types |
| `src/experiments.py` | `simulate()`, `test_p1_vs_p2()`, heatmap/plot utilities |
| `src/paralledized_MCTS.py` | Ray-based parallel MCTS implementation (`RootParallelMCTSAgent`) |

### Output structure

```
outputs/
└── <experiment>_seed_<N>/
    ├── .complete                   # marker written on successful completion (always skipped by run_batch)
    ├── config.json                # experiment config dump ({exp_name: params})
    ├── train_log.txt              # stdout log
    └── <game>_p1_round_<i>/       # or p2_round_<i>
        ├── model.pth              # policy_net/net state dict
        ├── result.csv             # MCTS eval: p1_winrate, p2_winrate, draw_rate
        └── loss_info.png          # training curves (or q_info.png for DQN)
```

## Important conventions

- Experiment config is auto-dumped as `outputs/<exp>_seed_<N>/config.json` at startup. `train.py` reads from `experiment_setting.json`, then writes the per-run config.
- Deterministic mode is enforced: `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
- Models are trained as **player 0** only. Self-play works because OpenSpiel's TicTacToe and Breakthrough have identical info states for both players (the board is always viewed from player 0's perspective). Othello differs — each player sees their own color as "self" — but the agent architecture handles this correctly via the legal mask.
- The `device` param defaults to `cuda` if available, else `cpu`. MCTS evaluation always runs on CPU.
- LGAN outputs `log(relu(attention) + ε)`. For DQN this maps to ℝ for MSE regression; for A2C the `log` feeds a softmax, giving `P(a) ∝ attention_score` with illegal actions naturally excluded (no explicit masking needed at the output layer).
